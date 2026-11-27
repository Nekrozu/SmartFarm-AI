import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime, timezone
from smartfarm import Observation, CROPS, SOILS, BOUNDS, CANDIDATES, train_model, recommend, record_decision

st.set_page_config(page_title='SmartFarm AI | Demo',page_icon='🌱',layout='wide')
st.title('🌱 SmartFarm AI')
st.caption('Conceptual agricultural decision support • Irrigation proof of concept')
st.warning('Educational simulation only. All training data, thresholds and forecasts are synthetic or hypothetical. No live sensors, farm validation or equipment control.')

@st.cache_resource
def load_model():
    return train_model()
model, band, metrics, coverage, results, data = load_model()
if 'audit' not in st.session_state:
    st.session_state.audit = []

page = st.sidebar.radio('Navigate',['Irrigation dashboard','Model evaluation','Decision log','System scope'])
if page == 'Irrigation dashboard':
    st.header('Field conditions')
    with st.form('field'):
        a,b,c = st.columns(3)
        crop = a.selectbox('Crop',CROPS)
        soil = a.selectbox('Soil type',SOILS,index=1)
        age = a.number_input('Crop age (days)',1,180,35)
        moisture = b.slider('Current soil moisture (%)',0.,60.,26.,.5)
        temp = b.slider('Temperature (°C)',15.,45.,31.,.5)
        hum = b.slider('Relative humidity (%)',0.,100.,78.,1.)
        rain = c.slider('Forecast rainfall (mm, next day)',0.,30.,0.,.5)
        freshness = c.number_input('Sensor age (hours)',0.,48.,.5,step=.5)
        ok = c.checkbox('Sensor quality check passed',value=True)
        submit = st.form_submit_button('Analyse field',type='primary')
    if submit or 'obs' not in st.session_state:
        st.session_state.obs = Observation(crop,soil,moisture,temp,hum,rain,age,freshness,ok)
        st.session_state.analysis_id = st.session_state.get('analysis_id',0)+1
    obs = st.session_state.obs
    result = recommend(obs,model,band)
    a,b,c,d = st.columns(4)
    a.metric('Soil moisture',f'{obs.moisture:.1f}%')
    b.metric('Temperature',f'{obs.temperature:.1f} °C')
    c.metric('Humidity',f'{obs.humidity:.0f}%')
    d.metric('Forecast rainfall',f'{obs.rain_mm:.1f} mm')
    st.subheader('Irrigation recommendation')
    st.caption(f'Analysed scenario: {obs.crop} · {obs.soil} · crop age {obs.age_days} days. Submit the form to update results.')
    if result['status']=='PROPOSED':
        st.success(f"Proposed irrigation depth: {result['amount']:g} mm — pending farmer review")
    elif result['status']=='BLOCKED': st.error('Advice blocked')
    else: st.warning('Manual review required')
    st.write(result['reason'])
    if result['options'] is not None:
        opts=result['options'].copy()
        opts['Band width']=band
        chart=px.line(opts,x='Irrigation (mm)',y='Predicted moisture (%)',error_y='Band width',markers=True,title='Predicted next-day moisture by candidate irrigation depth')
        lo,hi=BOUNDS[obs.crop]
        chart.add_hrect(y0=lo,y1=hi,fillcolor='green',opacity=.12,line_width=0,annotation_text='Illustrative target band')
        st.plotly_chart(chart,use_container_width=True)
        st.dataframe(opts.drop(columns='Band width').round(2),hide_index=True,use_container_width=True)
        st.caption('Uncertainty band derived from calibration residuals on synthetic fields. It is not a field-validated prediction interval. Water depth in mm equals litres per square metre, not total field volume.')
    st.subheader('Farmer review')
    key=st.session_state.analysis_id
    if st.session_state.get('last_review')==key:
        st.info('Decision recorded for this analysis. Analyse the field again to create a new review.')
    else:
        with st.form(f'review_{key}'):
            action=st.radio('Decision',['Approve','Modify','Reject'] if result['status']=='PROPOSED' else ['Reject'],horizontal=True)
            modified=st.selectbox('If modifying, request a new candidate (mm)',CANDIDATES) if result['status']=='PROPOSED' else None
            if st.form_submit_button('Record decision'):
                decision=record_decision(result,action,modified)
                st.session_state.audit.append({'timestamp_utc':datetime.now(timezone.utc).isoformat(timespec='seconds'),'crop':obs.crop,'soil':obs.soil,'moisture_pct':obs.moisture,'temperature_c':obs.temperature,'humidity_pct':obs.humidity,'forecast_rain_mm':obs.rain_mm,'crop_age_days':obs.age_days,'sensor_age_hours':obs.sensor_age_hours,'sensor_ok':obs.sensor_ok,'status':result['status'],'proposed_mm':result['amount'],'model_version':'synthetic-rf-v1',**decision})
                st.session_state.last_review=key
                st.rerun()
    st.caption('Review is a simulated approval record only; no valve or other equipment is actuated.')
elif page=='Model evaluation':
    st.header('Holdout evaluation')
    st.write('3,000 independent synthetic scenarios across 30 simulated fields. Training: 21 fields; uncertainty calibration: 4; final testing: 5. Field identifiers are excluded from model features.')
    st.dataframe(metrics.round(3),hide_index=True,use_container_width=True)
    a,b=st.columns(2)
    a.metric('Calibration error band',f'±{band:.2f} pp')
    b.metric('Held-out empirical coverage',f'{coverage:.1%}')
    st.plotly_chart(px.scatter(results,x='next_moisture',y='predicted',color=results.field_id.astype(str),labels={'next_moisture':'Synthetic observed moisture (%)','predicted':'Predicted moisture (%)','color':'Field'},title='Predicted vs simulated observed moisture'),use_container_width=True)
    st.caption('Persistence predicts that next-day moisture equals current moisture. This is a simple forecasting baseline, not the FAO-56 method or a comparison of actual irrigation policies. MAE/RMSE are percentage points. Synthetic-data results do not establish real-world water savings.')
    st.download_button('Download synthetic dataset',data.to_csv(index=False),'smartfarm_synthetic.csv','text/csv')
elif page=='Decision log':
    st.header('Session decision log')
    st.caption('Records exist only in this browser session and are not persistent audit storage.')
    if st.session_state.audit:
        df=pd.DataFrame(st.session_state.audit)
        st.dataframe(df,use_container_width=True,hide_index=True)
        st.download_button('Download decision log',df.to_csv(index=False),'smartfarm_decisions.csv','text/csv')
    else: st.info('No decisions recorded yet.')
else:
    st.header('System scope and limitations')
    st.markdown('''**Implemented:** reproducible synthetic dataset, Random Forest next-day soil moisture prediction, candidate scenario comparison, rule-based safeguards, uncertainty display, human review and synthetic holdout evaluation.

**Proposed, not implemented:** live sensors, locally validated agronomic thresholds, FAO-56 water-balance baseline, CNN disease detection, yield forecasting, secure persistent audit logs and equipment integration.

The simulator uses an assumed water-gain and drying equation. The model learns that artificial process; scenario comparisons are not evidence of real causal effects. Field trials, expert review and seasonal validation are required before real use.

**References:** [Breiman (2001), Random Forests](https://doi.org/10.1023/A:1010933404324); [Allen et al. (1998), FAO-56](https://www.fao.org/4/X0490E/x0490e00.htm); [NIST AI RMF (2023)](https://doi.org/10.6028/NIST.AI.100-1).''')
