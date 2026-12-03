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
