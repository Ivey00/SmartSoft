"""Measured inference-only parity across all 28 deployed model/task pairs."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(os.environ.get('SMARTSOFT_PROJECT_ROOT',str(Path(__file__).resolve().parents[1])))
sys.path.insert(0,str(ROOT/'smart-soft-saas-backend'))
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(2)
import web_api as api
from thermal_monitoring import service
from utils.persistence import DEFAULT_RESULTS_ROOT,ExperimentRun


def evaluate():
    results=[]
    for file in sorted(DEFAULT_RESULTS_ROOT.glob('*/results/*/*/manifest.json')):
        run=ExperimentRun(file.parent);m=run.manifest
        if m['status']!='COMPLETED' or m['synthetic_demo'] or (m.get('training_configuration') or {}).get('smoke'):continue
        p=pd.read_csv(run.read_artifact('predictions'))
        valid=p[p['partition'].eq('test') & p['actual'].notna() & p['predicted'].notna()]
        if valid.empty:raise ValueError('No eligible real prediction endpoint')
        # Use a previously evaluated endpoint with known input availability.
        selected=valid.iloc[-1]
        payload={'run_id':m['run_id'],'timestamp':selected['timestamp']}
        if 'station' in selected and pd.notna(selected['station']):payload['station']=selected['station']
        result=api.infer(payload)
        estimate=result.get('estimated_concentration')
        if estimate is None or not np.isfinite(estimate):raise RuntimeError(f'Inference failed: {m["model_id"]}/{m["dataset_id"]}: {result}')
        results.append({'dataset':m['dataset_id'],'family':m['model_id'],'payload':payload,'prediction':float(estimate)})
        print(m['dataset_id'],m['model_id'],estimate,flush=True)
    for family in ('linear','mlp','cnn','lstm'):
        data=service.replay_payload(180,model=family)
        last=data['rows'][-1];estimate=last['estimated_temperature_c']
        if estimate is None or not np.isfinite(estimate):raise RuntimeError('Thermal model inference unavailable')
        results.append({'dataset':'thermal','family':family,'prediction':float(estimate)})
        print('thermal',family,estimate,flush=True)
    if len(results)!=28:raise RuntimeError(f'Expected 28 model/task pairs, got {len(results)}')
    return results


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--write',type=Path);parser.add_argument('--compare',type=Path)
    args=parser.parse_args();started=time.perf_counter();results=evaluate()
    if args.compare:
        expected=json.loads(args.compare.read_text())['results'];by_key={(v['dataset'],v['family']):v for v in expected}
        for value in results:
            original=by_key[value['dataset'],value['family']]
            np.testing.assert_allclose(value['prediction'],original['prediction'],rtol=1e-5,atol=1e-4)
    output={'results':results,'elapsed_seconds':time.perf_counter()-started,'source':'actual recorded observations; no fitting'}
    if args.write:
        args.write.parent.mkdir(parents=True,exist_ok=True);args.write.write_text(json.dumps(output,indent=2),encoding='utf-8')
    print('ALL_28_MODELS_VERIFIED',output['elapsed_seconds'],flush=True)


if __name__=='__main__':main()
