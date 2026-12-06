"""Waitress WSGI transport over the existing read-only API handlers."""
import io
import os
from email.message import Message
from http import HTTPStatus
from types import SimpleNamespace
from urllib.parse import urlencode
from threading import Lock

from web_api import Handler
from app_environment import is_production, low_memory, release_memory

_REQUEST_LOCK=Lock()


class WSGIHandler(Handler):
    def __init__(self,environ):
        self.command=environ['REQUEST_METHOD']
        self.path=environ.get('PATH_INFO','/')
        if environ.get('QUERY_STRING'):self.path+='?'+environ['QUERY_STRING']
        self.headers=Message()
        for key,value in environ.items():
            if key.startswith('HTTP_'):self.headers[key[5:].replace('_','-')]=value
        for key in ('CONTENT_LENGTH','CONTENT_TYPE'):
            if environ.get(key):self.headers[key.replace('_','-')]=environ[key]
        length=int(environ.get('CONTENT_LENGTH') or 0)
        # Match the existing API request contract without reading unbounded bodies.
        self.rfile=io.BytesIO(environ['wsgi.input'].read(length) if 0<length<=8192 else b'')
        self.wfile=io.BytesIO()
        self.server=SimpleNamespace(server_port=int(environ.get('SERVER_PORT','10000')))
        self.response_headers=[];self.status=200

    def send_response(self,status,message=None):self.status=status
    def send_header(self,name,value):self.response_headers.append((name,str(value)))
    def end_headers(self):pass
    def log_message(self,*args):pass


def _application(environ,start_response):
    request=WSGIHandler(environ)
    if request.command=='GET':request.do_GET()
    elif request.command=='POST':request.do_POST()
    elif request.command=='HEAD':
        request.do_GET();request.wfile=io.BytesIO()
    else:request.respond({'error':'Method not allowed'},405)
    request.response_headers.extend([('Referrer-Policy','same-origin')])
    start_response(f'{request.status} {HTTPStatus(request.status).phrase}',request.response_headers)
    return [request.wfile.getvalue()]


def application(environ,start_response):
    # Serialize data/model work, while a second Waitress thread can answer health
    # probes and static files. Preserve the existing API and all requested data.
    path=environ.get('PATH_INFO','')
    if low_memory() and path.startswith('/api/') and path!='/api/health':
        with _REQUEST_LOCK:
            try:return _application(environ,start_response)
            finally:release_memory()
    return _application(environ,start_response)


def main():
    from waitress import serve
    port=int(os.environ.get('PORT','10000'))
    if not 1<=port<=65535:raise ValueError('Invalid PORT')
    print(f'SmartSoft {"production" if is_production() else "development"}: 0.0.0.0:{port}',flush=True)
    # Waiting data requests hold no model/frame allocations. Spare HTTP threads
    # let health/static traffic proceed while the single data-work slot is busy.
    serve(application,host='0.0.0.0',port=port,threads=8 if low_memory() else 2,max_request_body_size=8192,
          channel_timeout=60,clear_untrusted_proxy_headers=True)


if __name__=='__main__':main()
