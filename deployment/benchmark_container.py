"""Exercise the public production surface and record actual cgroup memory limits."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor


def docker(*args):
    return subprocess.check_output(['docker',*args],text=True).strip()


def run(memory,port,name):
    root=Path(__file__).resolve().parents[1]
    golden=json.loads((root/'deployment/golden-model-parity.json').read_text())['results']
    origin=f'http://127.0.0.1:{port}'
    start=time.perf_counter()
    docker('run','-d','--name',name,'--memory='+memory,'--memory-swap='+memory,'--cpus=2','-p',f'127.0.0.1:{port}:10000',
           '-e','SMARTSOFT_PUBLIC_URL='+origin,'smartsoft:production')
    result={'memory_limit':memory,'container':name,'image_bytes':int(docker('image','inspect','smartsoft:production','--format','{{.Size}}')),'checks':[]}
    def call(path,payload=None):
        data=json.dumps(payload).encode() if payload is not None else None
        request=urllib.request.Request(origin+path,data=data,headers={'Content-Type':'application/json','Origin':origin})
        then=time.perf_counter()
        with urllib.request.urlopen(request,timeout=120) as response:value=json.load(response)
        result['checks'].append({'path':path,'seconds':time.perf_counter()-then,'status':'passed'})
        return value
    try:
        for i in range(120):
            try:
                with urllib.request.urlopen(origin+'/api/health',timeout=2) as response:json.load(response)
                break
            except Exception:time.sleep(.5)
        else:raise RuntimeError('Startup timeout')
        result['startup_seconds']=time.perf_counter()-start
        result['idle_stats']=json.loads(docker('stats','--no-stream','--format','{{json .}}',name))
        catalog=call('/api/catalog')
        assert catalog['environment']=='production' and not catalog['capabilities']['local_hardware']
        assert len(catalog['runs'])==24 and len(catalog['datasets'])==6
        for task in ('co','nox','so2','o3','co2','co2_esp32'):call('/api/explore?dataset='+task+'&limit=2')
        for record in golden:
            if record['dataset']=='thermal':continue
            value=call('/api/inference',record['payload'])
            prediction=value['estimated_concentration']
            assert abs(prediction-record['prediction'])<=1e-4+abs(record['prediction'])*1e-5
        for model in ('linear','mlp','cnn','lstm'):
            replay=call('/api/thermal/replay?limit=180&model='+model)
            assert all(r['active_model']==model for r in replay['rows'])
        for fault in ('spike','offset','drift','frozen','missing','disconnection'):
            replay=call('/api/thermal/replay?limit=180&fault='+fault)
            assert replay['simulated_fault']
        ids=','.join(r['run_id'] for r in catalog['runs'] if r['dataset_id']=='so2')
        call('/api/comparison?dataset=so2&partition=test&runs='+ids)
        call('/api/quality?dataset=so2')
        # Browser panels and two visitors can issue independent data requests together.
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(call,('/api/explore?dataset=so2&limit=25','/api/explore?dataset=o3&limit=25')))
        for path in ('/api/thermal/live','/connectivity'):
            try:call(path)
            except urllib.error.HTTPError as exc:assert exc.code==404
            else:raise AssertionError('Excluded live endpoint exists')
        try:call('/api/thermal/control',{'action':'start'})
        except urllib.error.HTTPError as exc:assert exc.code==404
        else:raise AssertionError('Excluded live control exists')
        result['status']='PASSED'
    except Exception as exc:
        result.update(status='FAILED',error=f'{type(exc).__name__}: {exc}')
    finally:
        state=json.loads(docker('inspect','--format','{{json .State}}',name))
        result['container_state']=state
        if state['Running']:
            result['loaded_stats']=json.loads(docker('stats','--no-stream','--format','{{json .}}',name))
            peak=docker('exec',name,'cat','/sys/fs/cgroup/memory.peak')
            current=docker('exec',name,'cat','/sys/fs/cgroup/memory.current')
            result.update(cgroup_peak_bytes=int(peak),cgroup_current_bytes=int(current))
        result['elapsed_seconds']=time.perf_counter()-start
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--memory',default='2g');p.add_argument('--port',type=int,default=18081);p.add_argument('--name',default='smartsoft-production-benchmark');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();result=run(args.memory,args.port,args.name);args.output.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
