"""Prove recorded cloud routes do not initialize physical transports or sockets."""
import io
import json
import importlib.util
from pathlib import Path
import socket
import sys
import threading

sys.path.insert(0,'/app/smart-soft-saas-backend')
attempts=[]
def forbidden(self,address):
    attempts.append(str(address))
    raise AssertionError('Unexpected outgoing connection')
socket.socket.connect=forbidden
from production_server import application

def request(path):
    response={}
    def start(status,headers):response['status']=int(status.split()[0])
    raw=b''.join(application({'REQUEST_METHOD':'GET','PATH_INFO':path,'QUERY_STRING':'',
        'wsgi.input':io.BytesIO(),'CONTENT_LENGTH':'0','SERVER_PORT':'10000'},start))
    return response['status'],json.loads(raw)

assert request('/api/catalog')[0]==200
assert request('/api/thermal/summary')[0]==200
assert request('/api/thermal/replay')[0]==200
assert request('/api/thermal/live')[0]==404
assert request('/connectivity')[0]==404
from thermal_monitoring import service
assert service._THREAD is None
excluded=['thermal_monitoring.mqtt_client','thermal_monitoring.hardware_client','thermal_monitoring.data_collector']
assert not any(name in sys.modules for name in excluded)
assert not attempts
assert all(importlib.util.find_spec(name) is None for name in ('paho','psutil','matplotlib','pytest','notebook'))
print(json.dumps({'status':'PASSED','outgoing_connections':attempts,'live_worker':None,
    'excluded_modules_loaded':[name for name in excluded if name in sys.modules],
    'python_threads':[t.name for t in threading.enumerate()],
    'excluded_files_exist':{name:Path('/app/smart-soft-saas-backend/'+name.replace('.','/')+'.py').exists() for name in excluded}},indent=2))
