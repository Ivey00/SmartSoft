"""Scientific and transport boundaries of the local frontend integration."""
import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pytest

import web_api as api


def test_series_preserves_missing_hours_and_missing_aggregation_bins():
    frame = pd.DataFrame({'timestamp':pd.to_datetime(['2020-01-01 00:00','2020-01-01 02:00']), 'actual':[1.,3.]})
    dense = api.json_safe(api.series_records(frame,['actual']))
    assert len(dense) == 3
    assert dense[1]['actual'] is None
    assert api.json_safe(api.series_records(frame,['actual'],limit=1))[0]['actual'] is None


def test_series_refuses_station_mixing():
    frame = pd.DataFrame({'timestamp':pd.to_datetime(['2020-01-01','2020-01-01']), 'actual':[1.,2.]})
    with pytest.raises(ValueError,match='one station'):
        api.series_records(frame,['actual'])


def test_source_display_copy_normalizes_markers_without_altering_loader():
    display = api.observations('co')
    assert not (display.select_dtypes('number') == -200).any().any()
    assert display['CO(GT)'].isna().sum() == 1683
    assert (api.load_dataset('co')['CO(GT)'] == -200).sum() == 1683


def test_explorer_pagination_and_filter_statistics_agree():
    data = api.explore('co',{'start':['2005-04-01'], 'limit':['2'], 'offset':['2']})
    assert len(data['rows']) == 2
    assert data['total'] > 2
    assert data['rows'][0]['timestamp'] == pd.Timestamp('2005-04-01T02:00')
    assert sum(data['histogram']['counts']) == data['statistics']['CO(GT)']['count']


@pytest.mark.parametrize('query',[{'limit':['201']},{'offset':['-1']},{'column':['invented']},{'station':['fake']},{'start':['2006-01-01'],'end':['2005-01-01']}])
def test_explorer_rejects_invalid_query(query):
    with pytest.raises(ValueError): api.explore('co',query)


def test_inference_rejects_unregistered_artifact_path():
    with pytest.raises(ValueError,match='Select a completed'):
        api.infer({'run_id':'../../untrusted','timestamp':'2005-01-01'})


def test_json_has_no_nonfinite_numeric_literals():
    cleaned = api.json_safe({'a':np.float64(np.nan),'b':np.inf,'c':pd.Timestamp('2020-01-01')})
    assert cleaned == {'a':None,'b':None,'c':'2020-01-01T00:00:00'}
    json.dumps(cleaned,allow_nan=False)


def test_http_error_and_cross_origin_inference_boundaries():
    server=api.ThreadingHTTPServer(('127.0.0.1',0),api.Handler)
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    root=f'http://127.0.0.1:{server.server_port}'
    try:
        assert json.load(urlopen(root+'/api/health'))['mode']=='historical'
        with pytest.raises(HTTPError) as error: urlopen(root+'/api/unknown')
        assert error.value.code==404
        request=Request(root+'/api/inference',data=b'{}',headers={'Origin':'https://untrusted.example','Content-Type':'application/json'})
        with pytest.raises(HTTPError) as error: urlopen(request)
        assert error.value.code==403
    finally: server.shutdown();server.server_close();thread.join()


def test_comparison_never_accepts_missing_alignment_proofs():
    assert api.comparison_group({'dataset_id':'co'}, {}) is None
    metrics={'sample_alignment_sha256':'samples','actual_values_sha256':'targets'}
    first=api.comparison_group({'dataset_id':'co','feature_names':['a','b']},metrics)
    assert first == api.comparison_group({'dataset_id':'co','feature_names':['a','b']},metrics)
    assert first != api.comparison_group({'dataset_id':'co','feature_names':['b','a']},metrics)
    assert first != api.comparison_group({'dataset_id':'nox','feature_names':['a','b']},metrics)


def test_every_family_has_a_real_implementation_contract():
    from model_bridge import implementation_info
    assert all(implementation_info(family)['implementation_available'] for family in ('cnn','linear','lstm','mlp'))
    assert implementation_info('linear')['training_history_supported'] is False
    assert implementation_info('cnn')['input_layout'] == '(batch, features, window)'


def test_family_imports_do_not_reuse_each_others_model_modules():
    import sys
    from model_bridge import family_module
    previous=sys.modules.get('model')
    cnn=family_module('cnn')
    mlp=family_module('mlp')
    linear=family_module('linear')
    lstm=family_module('lstm')
    assert cnn.GasCNN.__name__=='GasCNN'
    assert mlp.GasMLP.__name__=='GasMLP'
    assert linear.LinearSensor.__name__=='LinearSensor'
    assert lstm.LSTMRegressor.__name__=='LSTMRegressor'
    assert cnn.GasCNN is not mlp.GasMLP
    assert sys.modules.get('model') is previous


@pytest.mark.parametrize('family',['cnn','mlp'])
def test_replay_uses_native_estimate_and_resets_stream_state(family):
    from model_bridge import replay_history
    class Engine:
        resets=0
        packets=[]
        def reset(self): self.resets+=1;self.packets=[]
        def update(self,**packet):
            self.packets.append(packet)
            return {'prediction':-2.,'estimated_value':-3.,'output_value':999.,
                    'prediction_available':True,'sensor_status':'UNAVAILABLE','status':'prediction_available'}
    engine=Engine()
    frame=api.observations('co').tail(2)
    result=replay_history(engine,family,frame,'co')
    assert engine.resets==1 and len(engine.packets)==2
    assert all('CO(GT)' not in p['measurements'] and 'measured_value' not in p for p in engine.packets)
    assert result['estimated_concentration'] == (-2. if family=='cnn' else -3.)
    assert result['fallback_enabled'] is False
    assert result['estimate_nonnegative'] is False
    assert result['limitations']


def test_linear_native_contract_preserves_unavailability():
    from model_bridge import replay_history
    class Engine:
        def predict_latest(self,history): return {'predicted':None,'prediction_available':False,'reason':'unresolved_inputs'}
    result=replay_history(Engine(),'linear',api.observations('co').tail(27),'co')
    assert result['estimated_concentration'] is None
    assert result['input_validation_status']=='UNAVAILABLE'
    assert result['reason']=='unresolved_inputs'


def test_registered_json_artifact_download_is_original_bytes(tmp_path,monkeypatch):
    artifact=tmp_path/'metrics.json';artifact.write_bytes(b'{"metrics": {"mae": 1.25}}\n')
    class Run:
        def read_artifact(self,key):
            assert key=='metrics'
            return artifact
    monkeypatch.setattr(api,'find_run',lambda identifier:Run())
    server=api.ThreadingHTTPServer(('127.0.0.1',0),api.Handler)
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        response=urlopen(f'http://127.0.0.1:{server.server_port}/api/artifact/known/metrics')
        assert response.read()==artifact.read_bytes()
        assert 'attachment' in response.headers['Content-Disposition']
    finally: server.shutdown();server.server_close();thread.join()


def test_comparison_aligns_all_four_families_and_preserves_gaps(monkeypatch):
    # Explicit test-only data. This fixture never enters the production catalog.
    frame=pd.DataFrame({'sample_id':['a','b','c'],
        'timestamp':pd.to_datetime(['2020-01-01 00:00','2020-01-01 01:00','2020-01-01 03:00']),
        'station':[None]*3,'actual':[1.,2.,4.],'predicted':[1.1,1.9,3.8],'partition':['test']*3})
    records=[{'run_id':family,'model_id':family,'dataset_id':'co','status':'COMPLETED','smoke':False,
              'metrics':{'test':{'total_samples':3}},'comparison_groups':{'test':'same-proof'}}
             for family in ('linear','cnn','lstm','mlp')]
    monkeypatch.setattr(api,'runs',lambda:records)
    monkeypatch.setattr(api,'find_run',lambda identifier:identifier)
    monkeypatch.setattr(api,'read_predictions',lambda run:frame.copy())
    result=api.json_safe(api.compare_runs({'dataset':['co'],'runs':['linear,cnn,lstm,mlp']}))
    assert result['samples']==3
    assert len(result['series'])==4
    assert result['series'][2]['actual'] is None
    assert all(result['series'][2][family] is None for family in ('linear','cnn','lstm','mlp'))
    assert result['series'][0]['linear']==1.1
    assert len(result['runs'])==4


def test_comparison_refuses_actual_target_disagreement_even_with_claimed_matching_hashes(monkeypatch):
    common=pd.DataFrame({'sample_id':['a'],'timestamp':pd.to_datetime(['2020-01-01']),
                         'station':[None],'actual':[1.],'predicted':[1.1],'partition':['test']})
    records=[{'run_id':family,'model_id':family,'dataset_id':'co','status':'COMPLETED','smoke':False,
              'metrics':{'test':{}},'comparison_groups':{'test':'same-proof'}} for family in ('cnn','mlp')]
    for record in records: record['metrics']['test']={'total_samples':1}
    monkeypatch.setattr(api,'runs',lambda:records)
    monkeypatch.setattr(api,'find_run',lambda identifier:identifier)
    def predictions(run):
        f=common.copy()
        if run=='mlp': f['actual']=2.
        return f
    monkeypatch.setattr(api,'read_predictions',predictions)
    with pytest.raises(ValueError,match='exact sample IDs'):
        api.compare_runs({'dataset':['co'],'runs':['cnn,mlp']})


def test_cancelled_client_request_does_not_attempt_a_second_response():
    handler=object.__new__(api.Handler)
    handler.path='/api/health'
    responses=[]
    def cancelled(*args,**kwargs):
        responses.append(args)
        raise ConnectionAbortedError('Client navigated away.')
    handler.respond=cancelled
    handler.do_GET()
    assert len(responses)==1
