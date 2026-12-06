"""Probe external HTTP health while cold and queued work runs at Free quotas."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time
import urllib.request


def docker(*args):return subprocess.check_output(['docker',*args],text=True).strip()


def run(name,port):
    origin=f'http://127.0.0.1:{port}'
    docker('run','-d','--name',name,'--memory=512m','--memory-swap=512m','--cpus=0.1',
        '-p',f'127.0.0.1:{port}:10000','-e','SMARTSOFT_PUBLIC_URL='+origin,'smartsoft:production')
    result={'container':name,'memory_limit':'512m','cpu_limit':0.1,'swap_disabled':True,
        'image':docker('image','inspect','smartsoft:production','--format','{{.Id}}'),
        'health_seconds':[],'checks':[]}
    def call(path,payload=None,timeout=120):
        start=time.perf_counter()
        data=json.dumps(payload).encode() if payload else None
        request=urllib.request.Request(origin+path,data=data,headers={'Content-Type':'application/json','Origin':origin})
        with urllib.request.urlopen(request,timeout=timeout) as response:value=json.load(response)
        elapsed=time.perf_counter()-start
        result['checks'].append({'path':path,'seconds':elapsed})
        return value
    def probe():
        start=time.perf_counter()
        with urllib.request.urlopen(origin+'/api/health',timeout=5) as response:
            assert json.load(response)['status']=='ok'
        result['health_seconds'].append(time.perf_counter()-start)
    def await_with_probes(futures):
        while not all(f.done() for f in futures):probe();time.sleep(1)
        return [f.result() for f in futures]
    started=time.perf_counter()
    try:
        for _ in range(120):
            try:probe();break
            except Exception:time.sleep(.5)
        else:raise TimeoutError('Startup timeout')
        result['startup_seconds']=time.perf_counter()-started
        with ThreadPoolExecutor(max_workers=4) as pool:
            catalog=await_with_probes([pool.submit(call,'/api/catalog')])[0]
            golden=json.loads((Path(__file__).parent/'golden-model-parity.json').read_text())['results']
            record=next(r for r in golden if r['dataset']=='co' and r['family']=='cnn')
            prediction=await_with_probes([pool.submit(call,'/api/inference',record['payload'])])[0]
            assert abs(prediction['estimated_concentration']-record['prediction'])<1e-4
            ids=','.join(r['run_id'] for r in catalog['runs'] if r['dataset_id']=='so2')
            path='/api/comparison?dataset=so2&partition=test&runs='+ids
            futures=[pool.submit(call,path),pool.submit(call,path),
                pool.submit(call,'/api/thermal/replay?limit=1200&model=cnn'),
                pool.submit(call,'/api/explore?dataset=o3&station=Dongsi&limit=25')]
            await_with_probes(futures)
        result['status']='PASSED'
    except Exception as exc:result.update(status='FAILED',error=f'{type(exc).__name__}: {exc}')
    result['state']=json.loads(docker('inspect','--format','{{json .State}}',name))
    if (not result['state']['Running'] or result['state']['OOMKilled']
            or result['state'].get('Health',{}).get('Status')!='healthy'):
        result.update(status='FAILED',error='Container must remain running, not OOM-killed, and Docker-healthy')
    if result['state']['Running']:
        result['cgroup_peak_bytes']=int(docker('exec',name,'cat','/sys/fs/cgroup/memory.peak'))
        result['loaded_stats']=json.loads(docker('stats','--no-stream','--format','{{json .}}',name))
    result['elapsed_seconds']=time.perf_counter()-started
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--name',default='smartsoft-free-health')
    parser.add_argument('--port',type=int,default=18086);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=run(args.name,args.port);args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('checks','health_seconds','state')},indent=2))
    raise SystemExit(0 if result['status']=='PASSED' else 1)
