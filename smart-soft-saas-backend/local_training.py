r"""Execute the original team trainers sequentially and verify real UI artifacts.

PowerShell (SmartSoft root):
  .\.venv\Scripts\python.exe smart-soft-saas-backend\local_training.py --model mlp --dataset co
  .\.venv\Scripts\python.exe smart-soft-saas-backend\local_training.py

Each child process loads exactly one family's original short-import modules.
No model architecture or training implementation is replaced here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np
import pandas as pd

from utils.config import PROJECT_ROOT, TimeSeriesConfig, get_dataset_config
from utils.data_pipeline import load_preparation_artifacts, prepare_dataset
from utils.metrics import evaluate_regression, evaluate_by_station, measure_execution
from utils.model_adapters import adapt_for_model
from utils.persistence import DEFAULT_RESULTS_ROOT, MODEL_DIRECTORIES, ExperimentRun, discover_runs, read_predictions
from utils.visualization import plot_regression_evaluation, plot_station_errors, plot_training_history

TASKS = ('co','nox','so2','o3')
MODELS = ('mlp','linear','cnn','lstm')
MLP_SELECTION = {'co':'B','nox':'A','so2':'initial','o3':'A'}


def utc(): return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)


def source_hashes():
    files=[PROJECT_ROOT/'datasets/AirQualityUCI.csv', *sorted((PROJECT_ROOT/'datasets').rglob('PRSA_Data_*.csv'))]
    if len(files)!=13: raise ValueError(f'Expected 13 raw CSVs, found {len(files)}.')
    return {p.relative_to(PROJECT_ROOT).as_posix():digest(p) for p in files}


def environment():
    import ctypes
    import torch
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),
                  *[(name,ctypes.c_ulonglong) for name in ('total_physical','available_physical','total_page','available_page','total_virtual','available_virtual','extended')]]
    memory={}
    if os.name=='nt':
        m=Memory();m.length=ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            memory={'total_ram_gib':m.total_physical/2**30,'available_ram_gib':m.available_physical/2**30}
    return {'recorded_at':utc(),'python':sys.version,'executable':sys.executable,'platform':platform.platform(),
            'processor':platform.processor(),'logical_cpus':os.cpu_count(),'torch':torch.__version__,
            'cuda_available':torch.cuda.is_available(),'device':'cpu',**memory,
            'free_disk_gib':shutil.disk_usage(PROJECT_ROOT).free/2**30,
            'framework_versions':{name:importlib.metadata.version(name) for name in ('numpy','pandas','scipy','scikit-learn','torch','joblib')},
            'dependency_check':subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True).stdout.strip()}


def parameters(family, task):
    folder=DEFAULT_RESULTS_ROOT/MODEL_DIRECTORIES[family]
    if family=='cnn':
        summaries=sorted((folder/'optimization_results'/task).glob('*/optimization_summary.json'))
        if not summaries: raise FileNotFoundError(f'Original CNN optimization summary missing for {task}.')
        source=summaries[-1];data=json.loads(source.read_text(encoding='utf-8'))
        if data['status']!='COMPLETED' or data['objective']!='validation_mse': raise ValueError('CNN selection is not a completed validation-MSE selection.')
        config=dict(data['best_hyperparameters']);config['conv_channels']=tuple(config['conv_channels'])
        return config, {'path':str(source.relative_to(PROJECT_ROOT)),'sha256':digest(source),'policy':'Replay original recorded validation-selected hyperparameters; no new search or test-based tuning.'}
    if family=='mlp':
        label=MLP_SELECTION[task]
        # The labels are the original validation-selection table in MLP/README.MD.
        if label=='initial': config=dict(hidden_dims=(64,32),epochs=5,batch_size=64,learning_rate=.001,patience=2)
        else:
            optimize=importlib.import_module('optimize')
            config=dict(optimize.TRIALS[label])
        source=folder/'README.MD'
        return config, {'path':str(source.relative_to(PROJECT_ROOT)),'sha256':digest(source),'selection_label':label,
                        'policy':'Replay the teammate-documented validation-selected configuration; no new search or test-based tuning.'}
    return {}, {'path':str((folder/'train.py').relative_to(PROJECT_ROOT)),
                'sha256':digest(folder/'train.py'),'policy':'Use the original trainer defaults and shared benchmark.'}


def existing_run(family,task):
    from model_bridge import inference_readiness
    candidates=[]
    for entry in discover_runs():
        if entry['model_id']!=family or entry['dataset_id']!=task: continue
        run=ExperimentRun(DEFAULT_RESULTS_ROOT/entry['run_directory'])
        available,_=inference_readiness(run)
        if not available: continue
        if 'SMOKE ONLY' in run.manifest.get('objective','').upper(): continue
        complete=all(key in run.manifest['artifact_paths'] for key in ('metrics','predictions'))
        candidates.append((complete,run.manifest['created_at'],run))
    return sorted(candidates,key=lambda item:(item[0],item[1]),reverse=True)[0][2] if candidates else None


def canonical_predictions(model,prepared,family,partition,batch_size):
    import torch
    records=[]
    model.eval()
    with torch.inference_mode():
        for batch in adapt_for_model(prepared.partitions[partition],family).iter_batches(batch_size):
            inputs=torch.from_numpy(np.ascontiguousarray(batch.inputs,dtype=np.float32))
            predicted=model(inputs).detach().cpu().numpy().astype(np.float64)
            if predicted.shape!=batch.original_targets.shape: raise ValueError('Model output shape disagrees with canonical targets.')
            if prepared.config.scale_target: predicted=prepared.scaler.inverse_transform_target(predicted)
            records.append(pd.DataFrame({'timestamp':batch.target_timestamps,'station':batch.stations,
                'sample_id':batch.sample_ids,'actual':batch.original_targets,'predicted':predicted,
                'dataset_id':prepared.dataset_id,'model_id':family,'partition':partition,'target_unit':prepared.target_unit}))
    return pd.concat(records,ignore_index=True)


def metrics_for(frame,prepared):
    arguments=dict(dataset_id=prepared.dataset_id,target_unit=prepared.target_unit,
                   sample_ids=frame.sample_id,prediction_sample_ids=frame.sample_id,invalid_policy='raise')
    metric=evaluate_regression(frame.actual,frame.predicted,**arguments)
    station=evaluate_by_station(frame.actual,frame.predicted,frame.station,**arguments) if frame.station.notna().any() else None
    return metric,station


def export_neural(run,prepared,family):
    import torch
    checkpoint=run.load_torch_checkpoint(map_location='cpu')
    module=importlib.import_module('model')
    cls=module.GasCNN if family=='cnn' else module.GasMLP
    architecture=dict(checkpoint['architecture_configuration'])
    if family=='cnn': architecture['conv_channels']=tuple(architecture['conv_channels'])
    model=cls(**architecture).cpu()
    model.load_state_dict(checkpoint['state_dict']);model.eval()
    batch_size=run.manifest['training_configuration']['batch_size']
    if 'predictions' in run.manifest['artifact_paths'] and 'metrics' in run.manifest['artifact_paths']:
        return
    frames=[];evaluations={};stations={};timings={}
    for partition in ('validation','test'):
        print(f'EXPORT {family}/{prepared.dataset_id}/{partition}: all accepted windows',flush=True)
        started=time.perf_counter()
        if family=='mlp':
            # Reuse the team's exact prediction/evaluation helper; its outer CLI
            # has author-machine run IDs that do not exist on this checkout.
            frame,metric,station=importlib.import_module('evaluate').predict_partition(model,prepared,batch_size,partition)
        elif partition=='test':
            frame,metric,station=importlib.import_module('evaluate').predict_test(model,prepared,batch_size)
        else:
            frame=canonical_predictions(model,prepared,family,partition,batch_size)
            metric,station=metrics_for(frame,prepared)
        # Explicit float64 retains the exact float32 model outputs in CSV text.
        frame['predicted']=frame.predicted.astype(np.float64)
        frames.append(frame);evaluations[partition]=metric
        if station is not None: stations[partition]=station
        timings[partition]={'all_windows_seconds':time.perf_counter()-started,'samples':len(frame)}
    if 'predictions' not in run.manifest['artifact_paths']: run.save_predictions(pd.concat(frames,ignore_index=True))
    if 'metrics' not in run.manifest['artifact_paths']: run.save_metrics(evaluations)
    if stations and 'station_metrics' not in run.manifest['artifact_paths']: run.save_json('station_metrics','station_metrics.json',stations)
    first=adapt_for_model(prepared.test,family).get_batch(range(min(256,len(prepared.test))))
    tensor=torch.from_numpy(np.ascontiguousarray(first.inputs,dtype=np.float32))
    with torch.inference_mode():
        timings['single']=measure_execution(lambda:model(tensor[:1]),warmup=2,repeats=10)
        timings['batch']=measure_execution(lambda:model(tensor),n_samples=len(tensor),batch_size=len(tensor),warmup=1,repeats=3)
    if 'inference_timing' not in run.manifest['artifact_paths']: run.save_json('inference_timing','inference_timing.json',timings)


def displays(run):
    from utils.animations import animate_predictions, animate_residuals, animate_training_history, export_html
    frame=read_predictions(run);test=frame[frame.partition.eq('test')]
    if test.empty: raise ValueError('Test prediction export is empty.')
    folder=run.directory/'web_integration';folder.mkdir(exist_ok=True)
    def figure(key,name,callback):
        if key in run.manifest['artifact_paths']: return
        path=folder/name
        if not path.exists(): callback(path)
        run.register_artifact(key,path.relative_to(run.directory).as_posix())
    figure('web_test_regression','test_regression.png',lambda p:plot_regression_evaluation(test,p))
    station=next(iter(test.station.dropna()),None)
    if station is not None: figure('web_station_errors','station_errors.png',lambda p:plot_station_errors(test,p))
    for name,animate in [('predictions',animate_predictions),('residuals',animate_residuals)]:
        figure(f'web_{name}_animation',f'{name}.html',lambda p,a=animate:export_html(a(test,station=station,max_frames=48),p,standalone=False))
    js=folder/'plotly.min.js'
    if js.exists() and 'web_plotly_js' not in run.manifest['artifact_paths']: run.register_artifact('web_plotly_js',js.relative_to(run.directory).as_posix())
    if 'history' in run.manifest['artifact_paths']:
        history=pd.read_csv(run.read_artifact('history'))
        figure('web_training_figure','training.png',lambda p:plot_training_history(history,p,dataset_id=run.manifest['dataset_id'],model_id=run.manifest['model_id']))
        figure('web_training_animation','training.html',lambda p:export_html(animate_training_history(history,dataset_id=run.manifest['dataset_id'],model_id=run.manifest['model_id'],max_frames=30),p,standalone=False))
    if 'report' not in run.manifest['artifact_paths']: run.generate_report()


def verify(run,prepared):
    from model_bridge import create_predictor,replay_history,inference_context_rows
    from web_api import observations
    family=run.manifest['model_id'];task=prepared.dataset_id
    for key in run.manifest['artifact_paths']: run.read_artifact(key)
    frame=read_predictions(run)
    saved=json.loads(run.read_artifact('metrics').read_text(encoding='utf-8'))
    checks={}
    for partition in ('validation','test'):
        data=frame[frame.partition.eq(partition)].reset_index(drop=True)
        expected=prepared.partitions[partition].sequences
        np.testing.assert_array_equal(data.sample_id.to_numpy(),expected.sample_ids)
        np.testing.assert_array_equal(pd.to_datetime(data.timestamp).to_numpy(dtype='datetime64[ns]'),np.asarray(expected.target_timestamps,dtype='datetime64[ns]'))
        actual=expected.original_target_array[expected.valid_target_indices]
        np.testing.assert_allclose(data.actual.to_numpy(),actual,rtol=0,atol=1e-12)
        metric,_=metrics_for(data,prepared)
        if partition not in saved: raise ValueError(f'Missing {partition} metrics.')
        for key,value in metric['metrics'].items():
            if value is None:
                if saved[partition]['metrics'][key] is not None: raise ValueError('Undefined metric mismatch.')
            else: np.testing.assert_allclose(saved[partition]['metrics'][key],value,rtol=1e-9,atol=1e-9)
        checks[partition]={'samples':len(data),'metrics_recalculated':True,'sample_order_verified':True,'physical_targets_verified':True}
    raw=observations(task)
    engine=create_predictor(run)
    validation=frame[frame.partition.eq('validation')]
    inference=None
    # Fixed early validation examples only. Test performance is never used to
    # select a model, configuration, endpoint, or acceptance threshold.
    for _,row in validation.iloc[30:100].iterrows():
        source=raw if pd.isna(row.station) else raw[raw.station.eq(row.station)]
        lower=prepared.validation.preprocessing.data.timestamp.min()
        history=source[source.timestamp.ge(lower)&source.timestamp.le(row.timestamp)].tail(run.manifest['window_size']+inference_context_rows(run.manifest))
        result=replay_history(engine,family,history,task)
        if result['prediction_available']:
            np.testing.assert_allclose(result['estimated_concentration'],row.predicted,rtol=2e-5,atol=2e-4)
            inference={'timestamp':result['timestamp'],'station':result['station'],'estimate':result['estimated_concentration'],
                       'saved_prediction':float(row.predicted),'target_unit':result['target_unit'],'same_pipeline_verified':True}
            break
    if inference is None: raise ValueError('No valid real historical inference among the fixed validation examples.')
    return {'verified_at':utc(),'artifact_hashes_verified':len(run.manifest['artifact_paths']),
            'feature_names':list(prepared.feature_names),'window_size':prepared.config.window_size,
            'partitions':checks,'historical_inference':inference,'test_metrics':saved['test']['metrics']}


def worker(family,task,output):
    started=time.perf_counter()
    folder=DEFAULT_RESULTS_ROOT/MODEL_DIRECTORIES[family]
    sys.path.insert(0,str(folder))
    import torch
    torch.set_num_threads(1)
    benchmark=json.loads((PROJECT_ROOT/'configs/shared_benchmark.json').read_text(encoding='utf-8'))
    config=TimeSeriesConfig(**benchmark['time_series'])
    run=existing_run(family,task)
    reused=run is not None
    selected,provenance=parameters(family,task)
    if run is None:
        print(f'TRAIN {family}/{task}: original configuration {selected}',flush=True)
        trainer=importlib.import_module('train')
        if family=='linear':
            run=trainer.train_dataset(task,config)
            prepared=prepare_dataset(task,config=config)
        else:
            prepared=prepare_dataset(task,config=config)
            if family=='lstm': run=trainer.train(task,prepared=prepared)
            else: run=trainer.train_prepared_model(prepared,**selected)
        run.save_json('local_execution','local_execution.json',{
            'executed_at':utc(),'trainer':str((folder/'train.py').relative_to(PROJECT_ROOT)),
            'configuration':selected,'configuration_source':provenance,'execution_wall_seconds_before_export':time.perf_counter()-started,
            'test_selection_policy':'No hyperparameter search or model selection uses the final test set.'})
    else:
        print(f'REUSE {family}/{task}: {run.directory}',flush=True)
        fitted=load_preparation_artifacts(run.directory/'preprocessing')
        prepared=prepare_dataset(task,config=fitted['config'])
    if family in ('cnn','mlp'): export_neural(run,prepared,family)
    elif family=='lstm' and 'metrics' not in run.manifest['artifact_paths']:
        importlib.import_module('evaluate').evaluate(run.directory,evaluate_test=True,prepared=prepared)
    if not reused: displays(run)
    print(f'VERIFY {family}/{task}: reload, hashes, full metrics, aligned labels and raw-history inference',flush=True)
    result=verify(run,prepared)
    result.update(model_id=family,dataset_id=task,run_id=run.manifest['run_id'],
                  artifact_path=str(run.directory.relative_to(PROJECT_ROOT)),reused=reused,
                  execution_wall_seconds=time.perf_counter()-started,status='VERIFIED',configuration_source=provenance)
    write_json(output,result)
    print('VERIFIED '+json.dumps({key:result[key] for key in ('model_id','dataset_id','run_id','reused','test_metrics')}),flush=True)


def report(root,environment_info,results,baseline):
    rows=[]
    for result in results:
        metric=result.get('test_metrics',{})
        rows.append({'model':result['model_id'],'pollutant':result['dataset_id'],'status':result['status'],
            'reused':result.get('reused'),'rmse':metric.get('rmse'),'r2':metric.get('r2'),
            'execution_seconds':result.get('execution_wall_seconds'),'artifact_path':result.get('artifact_path'),
            'error':result.get('error')})
    pd.DataFrame(rows).to_csv(root/'summary.csv',index=False)
    lines=['# Local team-model execution','',f'Recorded: {utc()}','',
        'All predictions/metrics come from original trainers and real source data. Existing valid checkpoints are reused.','',
        '| Model | Pollutant | Status | RMSE | R² | Artifact path |','|---|---|---|---:|---:|---|']
    for row in rows: lines.append(f"| {row['model']} | {row['pollutant']} | {row['status']} | {row['rmse']} | {row['r2']} | {row['artifact_path']} |")
    lines+=['','## Environment','',f"Python: {environment_info['python']}. PyTorch: {environment_info['torch']}. Device: CPU; CUDA: {environment_info['cuda_available']}.",
            '','Exact framework versions, RAM/disk, raw SHA-256 inventory, logs and per-task verification JSON accompany this report.',
            '','## Reproduction','', 'See docs/local_training.md for PowerShell commands and the configuration provenance recorded with every new run.',
            '','## Failures','']
    failures=[r for r in results if r['status']!='VERIFIED']
    lines.extend([f"- {r['model_id']}/{r['dataset_id']}: {r.get('error')} (see logs)." for r in failures] or ['None recorded.'])
    lines+=['','## Interpretation','',
        'Scores are separate per pollutant and physical unit. Final test scores are diagnostic only; they are not used to revise hyperparameters. Execution wall time includes preparation/export/verification. Epoch training durations and available inference latency are recorded in each model run. Existing LSTM experiments are preserved. Hardware remains historical/offline.']
    (root/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(root/'progress.json',{'updated_at':utc(),'results':results,'raw_hashes_before':baseline})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=MODELS,nargs='+',default=list(MODELS))
    parser.add_argument('--dataset',choices=TASKS,nargs='+',default=list(TASKS))
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--output',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        worker(args.model[0],args.dataset[0],args.output)
        return
    root=PROJECT_ROOT/'datasets/reports/local_training'/f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}'
    root.mkdir(parents=True);(root/'logs').mkdir()
    info=environment();baseline=source_hashes();write_json(root/'environment.json',info);write_json(root/'raw_hashes_before.json',baseline)
    results=[];report(root,info,results,baseline)
    print(f'EXECUTION REPORT: {root}',flush=True)
    for family in args.model:
        for task in args.dataset:
            name=f'{family}_{task}';output=root/f'{name}.json'
            command=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--model',family,'--dataset',task,'--output',str(output)]
            write_json(root/f'{name}_command.json',command)
            print(f'START {name} {utc()}',flush=True)
            with (root/'logs'/f'{name}.log').open('w',encoding='utf-8') as log:
                process=subprocess.Popen(command,cwd=PROJECT_ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                         text=True,encoding='utf-8',errors='replace',env={**os.environ,'PYTHONIOENCODING':'utf-8'})
                for line in process.stdout:
                    log.write(line);log.flush();print(line.rstrip(),flush=True)
                code=process.wait()
            if code==0 and output.is_file(): results.append(json.loads(output.read_text(encoding='utf-8')))
            else:
                error=(root/'logs'/f'{name}.log').read_text(encoding='utf-8')[-6000:]
                failed={'model_id':family,'dataset_id':task,'status':'FAILED','exit_code':code,'error':error}
                write_json(output,failed);results.append(failed)
            report(root,info,results,baseline)
    after=source_hashes();write_json(root/'raw_hashes_after.json',after)
    if baseline!=after: raise RuntimeError('Raw dataset hashes changed during execution.')
    print(f'COMPLETE: {root} ({sum(r["status"]=="VERIFIED" for r in results)}/{len(results)} verified)',flush=True)
    if any(r['status']!='VERIFIED' for r in results): sys.exit(1)


if __name__=='__main__': main()
