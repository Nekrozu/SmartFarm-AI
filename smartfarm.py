"""Synthetic educational irrigation proof of concept, not an agronomic controller."""
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

CROPS = ('Tomato', 'Cucumber', 'Lettuce')
SOILS = ('Sandy', 'Loam', 'Clay')
FEATURES = ['crop','soil','moisture','temperature','humidity','rain_mm','age_days','irrigation_mm']
# Illustrative scenario bounds, NOT validated agronomic thresholds.
BOUNDS = {'Tomato': (25., 34.), 'Cucumber': (27., 36.), 'Lettuce': (24., 33.)}
CANDIDATES = (0., 2., 4., 6., 8., 10., 12.)

@dataclass(frozen=True)
class Observation:
    crop: str = 'Tomato'
    soil: str = 'Loam'
    moisture: float = 22.
    temperature: float = 31.
    humidity: float = 78.
    rain_mm: float = 0.
    age_days: int = 35
    sensor_age_hours: float = 0.5
    sensor_ok: bool = True


def synthetic_data(seed=42, n_fields=30, rows_per_field=100):
    """Independent simulated daily scenarios; grouped by synthetic field, not real time series."""
    rng = np.random.default_rng(seed)
    rows = []
    for field in range(n_fields):
        crop = CROPS[field % len(CROPS)]
        soil = SOILS[(field // len(CROPS)) % len(SOILS)]
        gain = {'Sandy': .65, 'Loam': .85, 'Clay': 1.0}[soil]
        field_offset = rng.normal(0, .45)
        for _ in range(rows_per_field):
            m = rng.uniform(14, 42)
            temp = rng.uniform(23, 36)
            hum = rng.uniform(45, 95)
            rain = 0. if rng.random() < .65 else rng.uniform(0, 15)
            age = int(rng.integers(10, 90))
            water = float(rng.choice(CANDIDATES))
            loss = 2.2 + .20*(temp-23) + .035*(95-hum) + .014*age
            target = np.clip(m + gain*(water+.65*rain)-loss+field_offset+rng.normal(0,1.05), 5, 55)
            rows.append((field,crop,soil,m,temp,hum,rain,age,water,target))
    return pd.DataFrame(rows,columns=['field_id',*FEATURES,'next_moisture'])


def train_model(seed=42):
    data = synthetic_data(seed)
    # Entire fields held out; no field IDs in feature matrix.
    fields = np.random.default_rng(seed+1).permutation(data.field_id.unique())
    train = data[data.field_id.isin(fields[:21])].copy()
    validation = data[data.field_id.isin(fields[21:25])].copy()
    test = data[data.field_id.isin(fields[25:])].copy()
    transform = ColumnTransformer([('categories',OneHotEncoder(handle_unknown='ignore'),['crop','soil'])], remainder='passthrough')
    model = Pipeline([('features',transform),('forest',RandomForestRegressor(n_estimators=100,min_samples_leaf=4,random_state=seed,n_jobs=1))])
    model.fit(train[FEATURES],train.next_moisture)
    residual = np.abs(validation.next_moisture-model.predict(validation[FEATURES]))
    # Split-calibration residual band; empirical coverage on held-out synthetic fields, not a guarantee.
    rank = min(len(residual)-1, int(np.ceil((len(residual)+1)*.9))-1)
    band = float(np.sort(residual)[rank])
    pred = model.predict(test[FEATURES])
    baseline = test.moisture.to_numpy()
    metrics = pd.DataFrame([
        {'Model':'Random Forest','MAE (pp)':mean_absolute_error(test.next_moisture,pred),'RMSE (pp)':np.sqrt(mean_squared_error(test.next_moisture,pred))},
        {'Model':'Persistence baseline','MAE (pp)':mean_absolute_error(test.next_moisture,baseline),'RMSE (pp)':np.sqrt(mean_squared_error(test.next_moisture,baseline))}])
    coverage = float(np.mean(np.abs(test.next_moisture-pred)<=band))
    results = test[['field_id','next_moisture']].assign(predicted=pred,baseline=baseline)
    return model, band, metrics, coverage, results, data


def safety_check(obs):
    """Fail closed; thresholds are demo policies, not agronomic guidance."""
    if not obs.sensor_ok:
        return 'BLOCKED', 'Sensor unavailable or quality check failed.'
    vals = [obs.moisture,obs.temperature,obs.humidity,obs.rain_mm,obs.age_days,obs.sensor_age_hours]
    try:
        if not np.isfinite(np.asarray(vals,dtype=float)).all():
            return 'BLOCKED','Missing or invalid input.'
    except (TypeError,ValueError):
        return 'BLOCKED','Missing or invalid input.'
    if obs.crop not in CROPS or obs.soil not in SOILS:
        return 'BLOCKED','Unknown crop or soil category.'
    if obs.sensor_age_hours < 0 or obs.sensor_age_hours > 2:
        return 'BLOCKED','Sensor reading is stale or timestamp is invalid.'
    if not (14<=obs.moisture<=42 and 23<=obs.temperature<=36 and 45<=obs.humidity<=95 and 0<=obs.rain_mm<=15 and 10<=obs.age_days<=89):
        return 'BLOCKED','Input outside the simulated training range; manual review required.'
    if obs.rain_mm >= 8:
        return 'REVIEW','Substantial rain forecast: reassess manually before watering.'
    return 'READY','Input checks passed.'


def recommend(obs, model, band):
    status, reason = safety_check(obs)
    if status != 'READY':
        return {'status':status,'reason':reason,'amount':None,'options':None}
    values = asdict(obs)
    options = pd.DataFrame([{**values,'irrigation_mm':w} for w in CANDIDATES])[FEATURES]
    predictions = model.predict(options)
    low, high = BOUNDS[obs.crop]
    scenarios = pd.DataFrame({'Irrigation (mm)':CANDIDATES,'Predicted moisture (%)':predictions,'Lower (%)':predictions-band,'Upper (%)':predictions+band})
    feasible = scenarios[(scenarios['Lower (%)']>=low)&(scenarios['Upper (%)']<=high)]
    if feasible.empty:
        return {'status':'REVIEW','reason':'No candidate has its full uncertainty band inside the illustrative crop range. Seek manual review.','amount':None,'options':scenarios}
    selected = feasible.iloc[0]
    amount = float(selected['Irrigation (mm)'])
    return {'status':'PROPOSED','reason':'Smallest tested water depth with calibrated band within the illustrative crop range; farmer review required.','amount':amount,'options':scenarios}


def record_decision(result, action, modified=None):
    """Record an advisory decision only. No hardware integration."""
    if action not in ('Approve','Modify','Reject'):
        raise ValueError('Unknown action')
    if result['status'] != 'PROPOSED' and action != 'Reject':
        raise ValueError('Cannot approve or modify a blocked/manual-review recommendation.')
    if action == 'Modify':
        if modified not in CANDIDATES:
            raise ValueError('Select a simulated candidate.')
        # A modification is a request for manual reassessment, not a safety-approved action.
        return {'decision':'Modification requested — manual review','water_mm':modified}
    return {'decision':action,'water_mm':result['amount'] if action=='Approve' else None}
