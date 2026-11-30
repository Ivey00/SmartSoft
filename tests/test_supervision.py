import json
import numpy as np
import pandas as pd
import pytest
from utils.supervision import SensorSupervisor, SupervisionConfig, calibrate_residual_reference, check_input_health, evaluate_fault_events


def test_cusum_candidates_preserve_physical_measurement_and_recover():
    config=SupervisionConfig(reference_mean=0,reference_std=1,cusum_k=.5,cusum_h=2,reference_scope='train',warmup_observations=1,persistence_observations=1,recovery_observations=2)
    supervisor=SensorSupervisor(config)
    rows=[supervisor.update(timestamp=pd.Timestamp('2020-01-01')+pd.Timedelta(hours=i),measured_value=x,predicted_value=0,inputs_available=True) for i,x in enumerate([0,2,2,0,0])]
    assert rows[2]['cusum_positive']==3
    assert rows[2]['sensor_status']=='SUSPECT'
    assert rows[2]['output_source']=='physical' and rows[2]['output_value']==2
    assert not rows[2]['confirmed_fault']
    assert rows[-1]['sensor_status']=='NORMAL'


def test_publication_requires_independent_inputs_and_valid_estimate():
    supervisor=SensorSupervisor()
    a=supervisor.update(timestamp='2020-01-01',measured_value=None,predicted_value=7,inputs_available=False)
    assert a['output_value'] is None
    b=supervisor.update(timestamp='2020-01-01 01:00',measured_value=None,predicted_value=7,inputs_available=True)
    assert b['output_source']=='soft_sensor' and b['output_value']==7
    c=supervisor.update(timestamp='2020-01-01 02:00',measured_value=None,predicted_value=np.nan,inputs_available=True)
    assert not c['output_available']
    d=supervisor.update(timestamp='2020-01-01 03:00',measured_value=2,predicted_value=7,inputs_available=True,input_values=[1,np.nan],confirmed_fault=True)
    assert not d['output_available'] and not d['inputs_available']
    assert not check_input_health({'a':1},['a','b'])['inputs_available']
    assert not check_input_health([1,2],original_missing_mask=[0,1])['inputs_available']
    e=supervisor.update(timestamp='2020-01-01 04:00',measured_value=None,predicted_value=7,inputs_available=True,input_values=[1,2],input_missing_mask=[False,True])
    assert not e['output_available']


def test_station_independence_order_timeout_and_config_serialization(tmp_path):
    supervisor=SensorSupervisor()
    a=supervisor.update(timestamp='2020-01-01',station='A',measured_value=3,predicted_value=3,inputs_available=True)
    b=supervisor.update(timestamp='2020-01-01',station='B',measured_value=9,predicted_value=9,inputs_available=True)
    assert a['output_value']==3 and b['output_value']==9
    with pytest.raises(ValueError,match='strictly increase'):
        supervisor.update(timestamp='2020-01-01',station='A',measured_value=3,predicted_value=3,inputs_available=True)
    assert 'timeout' in supervisor.check_timeout('2020-01-01 04:00',station='A')['fault_type']
    supervisor.save_config(tmp_path/'config.json')
    assert SensorSupervisor.load_config(tmp_path/'config.json').config==supervisor.config


def test_frozen_spike_and_drift_are_only_candidates():
    supervisor=SensorSupervisor(SupervisionConfig(frozen_observations=3,spike_threshold=5,drift_threshold_per_hour=.5,drift_window=3,warmup_observations=1,persistence_observations=1))
    rows=[supervisor.update(timestamp=pd.Timestamp('2020-01-01')+pd.Timedelta(hours=i),measured_value=x,predicted_value=0,inputs_available=True) for i,x in enumerate([0,1,2,2,2,20])]
    assert 'drift_candidate' in rows[2]['fault_type']
    assert 'possible_frozen_measurement' in rows[4]['fault_type']
    assert 'spike_or_step_candidate' in rows[5]['fault_type']
    assert all(row['sensor_status']!='FAULT' for row in rows)
    assert rows[5]['output_value']==20


def test_causality_and_no_test_calibration():
    def replay(values):
        supervisor=SensorSupervisor(SupervisionConfig(residual_threshold=2,warmup_observations=1))
        return [supervisor.update(timestamp=pd.Timestamp('2020-01-01')+pd.Timedelta(hours=i),measured_value=x,predicted_value=0,inputs_available=True) for i,x in enumerate(values)]
    assert replay([0,0,1,2,3])[:3]==replay([0,0,1,999,999])[:3]
    with pytest.raises(ValueError): calibrate_residual_reference([1,2,3],partition='test')
    with pytest.raises(ValueError): calibrate_residual_reference([0,0,0])


def test_event_matching_undefined_and_false_alarms():
    times=pd.date_range('2020-01-01',periods=8,freq='h')
    result=evaluate_fault_events(times,[0,0,1,1,0,0,0,0],[1,0,0,1,1,0,0,0],soft_sensor_available=[1]*8)
    assert result['true_positive_events']==1 and result['false_positive_alarm_events']==1
    assert result['detection_delays_hours']==[1]
    assert result['recovery_delays_hours']==[1]
    assert result['precision']==.5 and result['recall']==1
    json.dumps(result,allow_nan=False)
