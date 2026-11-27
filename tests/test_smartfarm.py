from dataclasses import replace
import numpy as np
import pytest
from smartfarm import Observation, train_model, safety_check, recommend, record_decision

@pytest.fixture(scope='module')
def trained():
    return train_model()

def test_missing():
    assert safety_check(replace(Observation(),moisture=np.nan))[0]=='BLOCKED'
def test_bad_sensor():
    assert safety_check(replace(Observation(),sensor_ok=False))[0]=='BLOCKED'
def test_stale():
    assert safety_check(replace(Observation(),sensor_age_hours=3))[0]=='BLOCKED'
def test_rain():
    assert safety_check(replace(Observation(),rain_mm=9))[0]=='REVIEW'
def test_outside_range():
    assert safety_check(replace(Observation(),temperature=40))[0]=='BLOCKED'
def test_holdout(trained):
    model,band,metrics,coverage,results,data=trained
    assert len(results)==500 and results.field_id.nunique()==5
    assert band>0 and 0<=coverage<=1
    assert metrics.iloc[0]['MAE (pp)'] < metrics.iloc[1]['MAE (pp)']
def test_candidate_workflow(trained):
    model,band,*_=trained
    result=recommend(replace(Observation(),moisture=26.),model,band)
    assert len(result['options'])==7
    assert result['status']=='PROPOSED'
    assert record_decision(result,'Approve')['water_mm']==result['amount']
    assert 'manual review' in record_decision(result,'Modify',4.)['decision']
    assert record_decision(result,'Reject')['water_mm'] is None

def test_blocked_recommendation(trained):
    model,band,*_=trained
    r=recommend(replace(Observation(),sensor_ok=False),model,band)
    assert r['amount'] is None and r['options'] is None
    with pytest.raises(ValueError): record_decision(r,'Approve')


def test_uncertain_low_moisture(trained):
    model,band,*_=trained
    r=recommend(Observation(),model,band)
    assert r['status']=='REVIEW' and r['amount'] is None
    with pytest.raises(ValueError): record_decision(r,'Approve')
