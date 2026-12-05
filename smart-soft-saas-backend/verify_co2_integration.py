"""Real HTTP checks for eight CO2 runs and sixteen preserved original models."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
import numpy as np

from utils.config import PROJECT_ROOT
from utils.bolzano import REPORT_ROOT,source_hashes
from local_training import write_json


def request(base,path,payload=None):
    req=Request(base+'/api/'+path,data=json.dumps(payload).encode() if payload else None,
                headers={'Content-Type':'application/json'} if payload else {})
    with urlopen(req,timeout=180) as response: return json.load(response)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--api',default='http://127.0.0.1:8767');args=parser.parse_args()
    catalog=request(args.api,'catalog')
    if len({d['pollutant_id'] for d in catalog['datasets']})!=5: raise ValueError('Expected five independent pollutant groups.')
    if catalog['warnings']: raise ValueError(f'Artifact warnings: {catalog["warnings"]}')
    responses=[];comparisons=[]
    legacy=PROJECT_ROOT/'datasets/reports/local_training/20261203T201025-e8f806c1'
    for task in ('co','nox','so2','o3','co2','co2_esp32'):
        ids=[]
        for family in ('linear','cnn','lstm','mlp'):
            folder=REPORT_ROOT if task.startswith('co2') else legacy
            proof=json.loads((folder/f'{family}_{task}.json').read_text())
            run=next(r for r in catalog['runs'] if r['run_id']==proof['run_id'])
            if not run['inference_available']: raise ValueError('Saved run unavailable through registry.')
            ids.append(run['run_id'])
            example=proof['historical_inference']
            result=request(args.api,'inference',{'run_id':run['run_id'],'timestamp':example['timestamp'],'station':example['station']})
            if not result['prediction_available']: raise ValueError(f'Valid history unavailable: {family}/{task}')
            np.testing.assert_allclose(result['estimated_concentration'],example['saved_prediction'],rtol=2e-5,atol=2e-4)
            if task.startswith('co2') and result['target_unit']!='ppm': raise ValueError('CO2 physical unit must be ppm.')
            responses.append({'model':family,'task':task,'run_id':run['run_id'],'inference':result})
            print('NATIVE HTTP VERIFIED',family,task,flush=True)
        for partition in ('validation','test'):
            data=request(args.api,'comparison?'+urlencode({'dataset':task,'partition':partition,'runs':','.join(ids)}))
            if len(data['runs'])!=4 or data['samples']<=0: raise ValueError('Four-model comparison unavailable.')
            comparisons.append({'task':task,'partition':partition,'samples':data['samples'],'models':4})
        if task.startswith('co2'):
            quality=request(args.api,'quality?'+urlencode({'dataset':task}))
            if quality['review']['rows']!=8784: raise ValueError('Wrong CO2 quality scope.')
            data=request(args.api,'explore?'+urlencode({'dataset':task,'start':'2024-12-01','end':'2024-12-02'}))
            if data['unit']!='ppm' or data['total']<=0: raise ValueError('CO2 explorer missing real data.')
            if task=='co2_esp32' and ({'Noise','Pressure'}&set(data['columns'])): raise ValueError('ESP32 profile exposed unsupported input channels.')
    baseline=json.loads((REPORT_ROOT/'existing_artifacts_before.json').read_text())
    for relative,value in baseline.items():
        if hashlib.sha256((PROJECT_ROOT/relative).read_bytes()).hexdigest()!=value['manifest_sha256']: raise ValueError('Existing manifest changed.')
    if source_hashes()!=json.loads((REPORT_ROOT/'pre_training_hashes.json').read_text()): raise ValueError('Bolzano files changed.')
    old=json.loads((legacy/'raw_hashes_before.json').read_text())
    for relative,value in old.items():
        if hashlib.sha256((PROJECT_ROOT/relative).read_bytes()).hexdigest()!=value: raise ValueError('Original raw dataset changed.')
    write_json(REPORT_ROOT/'http_verification.json',{'status':'PASS','native_model_checks':responses,'comparisons':comparisons,
        'original_20_manifests_unchanged':True,'all_raw_hashes_unchanged':True,'pollutants':5,
        'co2_profiles':2,'co2_model_checks':8,'legacy_model_checks':16,'catalog_warnings':[]})
    print('PASS: 24 NATIVE MODEL CHECKS, 12 ALIGNED COMPARISONS; ORIGINAL ARTIFACTS AND ALL RAW HASHES UNCHANGED',flush=True)


if __name__=='__main__': main()
