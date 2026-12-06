"""Mode isolation and public transport boundaries; no physical devices needed."""
import io
import json
from pathlib import Path
import pytest
from app_environment import environment, capabilities, project_path
from production_server import application


def request(path,method='GET',body=None,origin=None):
    raw=json.dumps(body).encode() if body is not None else b''
    environ={'REQUEST_METHOD':method,'PATH_INFO':path,'QUERY_STRING':'','wsgi.input':io.BytesIO(raw),
             'CONTENT_LENGTH':str(len(raw)),'SERVER_PORT':'10000'}
    if origin:environ['HTTP_ORIGIN']=origin
    response={}
    def start(status,headers):response.update(status=int(status.split()[0]),headers=dict(headers))
    response['body']=b''.join(application(environ,start))
    return response


def test_local_is_default_and_production_is_explicit(monkeypatch):
    monkeypatch.delenv('SMARTSOFT_ENV',raising=False)
    assert environment()=='development' and capabilities()['local_hardware']
    monkeypatch.setenv('SMARTSOFT_ENV','production')
    assert not capabilities()['local_hardware']
    monkeypatch.setenv('SMARTSOFT_ENV','invalid')
    with pytest.raises(ValueError):environment()


@pytest.mark.parametrize('path,method',[('/api/thermal/live','GET'),('/api/thermal/control','POST'),('/connectivity','GET')])
def test_production_has_no_live_routes(monkeypatch,path,method):
    monkeypatch.setenv('SMARTSOFT_ENV','production')
    r=request(path,method,{'action':'start'} if method=='POST' else None)
    assert r['status']==404


def test_low_level_live_initialization_is_blocked(monkeypatch):
    monkeypatch.setenv('SMARTSOFT_ENV','production')
    from thermal_monitoring import runtime,service
    from thermal_monitoring.hardware_client import HardwareClient
    from thermal_monitoring.mqtt_client import SensorSubscriber
    for call in (lambda:HardwareClient({}),lambda:SensorSubscriber({}),lambda:runtime.live_loop(0),lambda:service.control('start')):
        with pytest.raises(PermissionError):call()


def test_public_https_origin_is_explicit(monkeypatch):
    monkeypatch.setenv('SMARTSOFT_ENV','production')
    monkeypatch.setenv('RENDER_EXTERNAL_URL','https://smartsoft-example.onrender.com')
    # Valid origin reaches inference validation, foreign origins stop before it.
    allowed=request('/api/inference','POST',{},'https://smartsoft-example.onrender.com')
    denied=request('/api/inference','POST',{},'https://untrusted.example')
    assert allowed['status']==400 and denied['status']==403


def test_recorded_endpoints_remain_available(monkeypatch):
    monkeypatch.setenv('SMARTSOFT_ENV','production')
    assert request('/api/health')['status']==200
    summary=request('/api/thermal/summary')
    assert summary['status']==200 and len(json.loads(summary['body'])['models'])==4


def test_relocated_artifacts_and_escape_rejection(tmp_path):
    assert project_path('smart-soft-saas-backend/thermal_monitoring/artifacts/run',tmp_path).is_relative_to(tmp_path)
    with pytest.raises(ValueError):project_path('../outside',tmp_path)
