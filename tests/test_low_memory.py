"""Exact station reads, model lifecycle and request isolation for small hosts."""
from concurrent.futures import ThreadPoolExecutor
import threading
import pandas as pd
import pytest

from app_environment import low_memory
from utils import data_loader
from utils.config import get_dataset_config
import web_api
import production_server


def test_memory_policy_does_not_change_development(monkeypatch):
    monkeypatch.setenv('SMARTSOFT_ENV','development')
    monkeypatch.setenv('SMARTSOFT_LOW_MEMORY','1')
    assert not low_memory()
    monkeypatch.setenv('SMARTSOFT_ENV','production')
    assert low_memory()
    monkeypatch.setenv('SMARTSOFT_LOW_MEMORY','0')
    assert not low_memory()


@pytest.mark.parametrize('task',['so2','o3'])
def test_station_reads_equal_original_archive_without_using_its_cache(monkeypatch,task):
    original=data_loader.load_dataset(task)
    # A low-memory station request must work even if archive loading is forbidden.
    monkeypatch.setattr(data_loader,'load_prsa',lambda *a:pytest.fail('Loaded entire archive'))
    for station in ('Aotizhongxin','Dongsi','Wanshouxigong'):
        actual=data_loader.load_dataset(task,station=station)
        expected=original.loc[original.station.eq(station)].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual,expected)
    with pytest.raises(ValueError,match='Unknown station'):
        data_loader.load_dataset(task,station='../Dongsi')


def test_low_memory_catalog_preserves_full_archive_statistics(monkeypatch):
    monkeypatch.setenv('SMARTSOFT_ENV','production')
    web_api._station_catalog.cache_clear()
    frame=web_api.observations('so2')
    item=web_api._station_catalog('so2')
    target=get_dataset_config('so2').target_column
    assert item['rows']==len(frame)
    assert item['stations']==sorted(frame.station.unique())
    assert item['start']==frame.timestamp.min() and item['end']==frame.timestamp.max()
    assert item['missing_target_pct']==pytest.approx(frame[target].isna().mean()*100)
    first=frame.loc[frame.station.eq(item['station'])]
    assert item['latest']==first[target].iloc[-1]
    assert item['last_valid_timestamp']==first.loc[first[target].notna(),'timestamp'].iloc[-1]
    pd.testing.assert_frame_equal(pd.DataFrame(item['trend']),first.tail(72)[['timestamp',target]].rename(columns={target:'value'}).reset_index(drop=True))


def test_production_does_not_retain_predictors(monkeypatch):
    monkeypatch.setenv('SMARTSOFT_ENV','production')
    loads=[]
    monkeypatch.setattr(web_api,'find_run',lambda run:run)
    def factory(run):loads.append(run);return object()
    monkeypatch.setattr(web_api,'create_predictor',factory)
    first=web_api.predictor('one')
    assert web_api.predictor('one') is not first
    web_api.predictor('two')
    assert loads==['one','one','two']


def test_heavy_requests_are_serialized_but_health_is_independent(monkeypatch):
    monkeypatch.setenv('SMARTSOFT_ENV','production')
    monkeypatch.setattr(production_server,'release_memory',lambda:None)
    entered=threading.Event();resume=threading.Event();seen=[]
    def transport(environ,start):
        path=environ['PATH_INFO'];seen.append(path)
        if path=='/api/first':entered.set();assert resume.wait(5)
        return [b'ok']
    monkeypatch.setattr(production_server,'_application',transport)
    def call(path):return production_server.application({'PATH_INFO':path},lambda *a:None)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first=pool.submit(call,'/api/first');assert entered.wait(2)
        second=pool.submit(call,'/api/second')
        assert pool.submit(call,'/api/health').result(timeout=2)==[b'ok']
        assert '/api/second' not in seen
        resume.set();assert first.result()==second.result()==[b'ok']
