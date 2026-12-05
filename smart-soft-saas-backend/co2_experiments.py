"""Original four architectures, two registered CO2 profiles, real local runs."""
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import importlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from utils.config import PROJECT_ROOT,get_benchmark_config,get_dataset_config
from utils.bolzano import REPORT_ROOT,source_hashes
from utils.data_loader import load_dataset
from utils.data_pipeline import prepare_dataset
from utils.persistence import ExperimentRun,read_predictions
from utils.metrics import evaluate_regression,evaluate_by_station,measure_execution
from utils.model_adapters import adapt_for_model
from local_training import existing_run,canonical_predictions,metrics_for,displays,verify,write_json

PROFILES=('co2','co2_esp32')
FAMILIES=('linear','mlp','cnn','lstm')


def quality_reports(prepared):
    from utils.outlier_detection import StatisticalOutlierDetector
    from utils.data_quality_review import missing_intervals,summarize_runs
    task=prepared.dataset_id;c=get_dataset_config(task)
    raw=load_dataset(task)
    processed=[p.preprocessing for p in prepared.partitions.values()]
    rolling=pd.concat([p.anomaly_mask for p in processed],ignore_index=True)
    methods={};counts={column:{} for column in c.feature_columns}
    for method in ('sigma','hampel','rolling_hampel'):
        if method=='rolling_hampel': mask=rolling
        else: mask=StatisticalOutlierDetector(task,method=method,k=3).fit(prepared.train.preprocessing.data).detect(raw).mask
        union=int(mask.any(axis=1).sum())
        methods[method]={'flagged_rows':union,'flagged_rows_pct':100*union/len(raw),
                         'scored_rows':len(raw),'scope':'Training-fitted reference' if method!='rolling_hampel' else 'Past-only references reset at partition boundaries'}
        for name in c.feature_columns: counts[name][method]=int(mask[name].sum())
    features=[{'feature':name,'missing_before':int(raw[name].isna().sum()),'missing_after':int(raw[name].isna().sum()),
               'missing_before_pct':float(raw[name].isna().mean()*100),'missing_after_pct':float(raw[name].isna().mean()*100),'repaired_cells':0} for name in c.feature_columns]
    intervals=missing_intervals(raw,task,'before_fill')
    review={'dataset_id':task,'rows':len(raw),'station_count':None,'target':'CO2','target_unit':'ppm','missing_values':features,
        'cleaning':{'missing_target_count':int(raw.CO2.isna().sum()),'temporal_gaps':{'count':0}},
        'methods':methods,'anomaly_feature_counts':counts,'missing_run_summaries':summarize_runs(intervals,list(c.feature_columns)),
        'rolling_mad_diagnostics':{'interpretation':'Quantized humidity/noise may create zero-MAD histories. Flags are candidates only.'},
        'constant_feature_descriptors':{'constant_inputs':[col for col in c.feature_columns if raw[col].nunique()<=1]},
        'rain_influence':None,'overlap_common_post_reference_scope':None,'rolling_attribution':None,
        'figures':['figures/source_and_distribution.png','figures/correlation_and_missingness.png','figures/missing_heatmap.png',
                   'figures/co2_comparison.png','figures/co2_esp32_comparison.png','figures/profiles_comparison.png']}
    write_json(REPORT_ROOT/f'{task}_review.json',review)
    write_json(REPORT_ROOT/f'{task}_features.json',{'dataset_id':task,'original_feature_names':c.feature_columns,
        'final_feature_names':prepared.feature_names,'feature_descriptions':prepared.train.engineered.descriptions,
        'default_configuration':asdict(prepared.train.engineered.config),'target_column':'CO2','target_unit':'ppm'})
    write_json(REPORT_ROOT/f'{task}_sequences.json',prepared.metadata)


def baselines(prepared):
    raw=load_dataset(prepared.dataset_id).set_index('timestamp')
    mean=float(prepared.train.preprocessing.data.CO2.mean())
    results={}
    for name in ('validation','test'):
        seq=prepared.partitions[name].sequences
        actual=seq.original_target_array[seq.valid_target_indices]
        ids=seq.sample_ids
        timestamps=pd.DatetimeIndex(seq.target_timestamps)
        prior=raw.CO2.shift(1).reindex(timestamps).to_numpy()
        results[name]={
            'training_target_mean':evaluate_regression(actual,np.full(len(actual),mean),dataset_id=prepared.dataset_id,target_unit='ppm',sample_ids=ids),
            'causal_measured_persistence':evaluate_regression(actual,prior,dataset_id=prepared.dataset_id,target_unit='ppm',sample_ids=ids,invalid_policy='report')}
    return {'training_mean_ppm':mean,'metrics':results,'persistence_is_diagnostic_reference_only':True,
            'persistence_uses_previous_physical_CO2_label_not_available_to_a_target_free_soft_sensor':True}


def worker(family,task):
    from utils.persistence import DEFAULT_RESULTS_ROOT,MODEL_DIRECTORIES
    folder=DEFAULT_RESULTS_ROOT/MODEL_DIRECTORIES[family]
    sys.path.insert(0,str(folder))
    import torch
    torch.set_num_threads(1)
    config=get_benchmark_config(task)
    parameters=json.loads((PROJECT_ROOT/'configs/co2_benchmark.json').read_text(encoding='utf-8'))['training'][family]
    old=existing_run(family,task)
    prepared=prepare_dataset(task,config=config)
    quality_reports(prepared)
    started=time.perf_counter()
    if old is not None:
        run=old;print('REUSE',run.directory,flush=True)
    else:
        trainer=importlib.import_module('train')
        if family=='linear': run=trainer.train_dataset(task,config)
        elif family=='lstm':
            settings=importlib.import_module('config').TrainingConfig(**parameters)
            run=trainer.train(task,config=settings,prepared=prepared)
        else:
            parameters=dict(parameters)
            for key in ('hidden_dims','conv_channels'):
                if key in parameters: parameters[key]=tuple(parameters[key])
            run=trainer.train_prepared_model(prepared,**parameters)
        run.save_json('co2_experiment','co2_experiment.json',{'profile':'B / ESP32-compatible' if task.endswith('esp32') else 'A / Full-feature',
            'benchmark':json.loads((PROJECT_ROOT/'configs/co2_benchmark.json').read_text(encoding='utf-8')),
            'predeclared_training_parameters':parameters,'raw_hashes':source_hashes(),
            'target_semantics':'Hourly mean measured CO2 in ppm. Model inputs never contain current, historical or future CO2.',
            'training_wall_seconds_including_original_trainer_exports':time.perf_counter()-started})
    if 'metrics' not in run.manifest['artifact_paths'] or 'predictions' not in run.manifest['artifact_paths']:
        if family=='lstm':
            engine=importlib.import_module('inference').LSTMPredictor(run.directory)
            model=engine.model
        else:
            checkpoint=run.load_torch_checkpoint(map_location='cpu')
            cls=getattr(importlib.import_module('model'),'GasCNN' if family=='cnn' else 'GasMLP')
            kwargs=dict(checkpoint['architecture_configuration'])
            if 'conv_channels' in kwargs: kwargs['conv_channels']=tuple(kwargs['conv_channels'])
            model=cls(**kwargs);model.load_state_dict(checkpoint['state_dict'])
        frames=[];metrics={}
        for partition in ('validation','test'):
            frame=canonical_predictions(model,prepared,family,partition,64)
            metric,_=metrics_for(frame,prepared);frames.append(frame);metrics[partition]=metric
        if 'predictions' not in run.manifest['artifact_paths']: run.save_predictions(pd.concat(frames,ignore_index=True))
        if 'metrics' not in run.manifest['artifact_paths']: run.save_metrics(metrics)
    if 'co2_baselines' not in run.manifest['artifact_paths']: run.save_json('co2_baselines','co2_baselines.json',baselines(prepared))
    if 'co2_supervision_configuration' not in run.manifest['artifact_paths']:
        run.save_json('co2_supervision_configuration','co2_supervision_configuration.json',{
            'physical_sensor_accuracy_ppm':100,'health_concentration_alerts':'NOT_CONFIGURED',
            'live_hardware':'DISCONNECTED','threshold_fit_scope':'training residuals only',
            'replacement_policy':'Diagnostic only. Controlled simulations may explicitly assume a trusted estimator; never automatic physical replacement.'})
    displays(run)
    proof=verify(run,prepared)
    proof.update(model_id=family,dataset_id=task,run_id=run.manifest['run_id'],
                 artifact_path=str(run.directory.relative_to(PROJECT_ROOT)),status='VERIFIED',
                 validation_metrics=json.loads(run.read_artifact('metrics').read_text())['validation']['metrics'],
                 execution_wall_seconds=time.perf_counter()-started)
    write_json(REPORT_ROOT/f'{family}_{task}.json',proof)
    print('VERIFIED',family,task,proof['validation_metrics'],proof['test_metrics'],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true');parser.add_argument('--model',choices=FAMILIES)
    parser.add_argument('--profile',choices=PROFILES)
    args=parser.parse_args()
    audit=REPORT_ROOT/'dataset_audit.json'
    if not audit.is_file() or json.loads(audit.read_text())['status']!='SUITABLE_WITH_DOCUMENTED_LIMITATIONS':
        raise RuntimeError('Complete the dataset audit before training.')
    if args.worker: worker(args.model,args.profile);return
    baseline=source_hashes();write_json(REPORT_ROOT/'pre_training_hashes.json',baseline)
    logs=REPORT_ROOT/'logs';logs.mkdir(exist_ok=True)
    for task in (args.profile,) if args.profile else PROFILES:
        for family in (args.model,) if args.model else FAMILIES:
            command=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--model',family,'--profile',task]
            print('START',task,family,flush=True)
            with (logs/f'{family}_{task}.log').open('a',encoding='utf-8') as log:
                process=subprocess.Popen(command,cwd=PROJECT_ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                    text=True,encoding='utf-8',errors='replace',env={**__import__('os').environ,'PYTHONIOENCODING':'utf-8'})
                for line in process.stdout: log.write(line);log.flush();print(line.rstrip(),flush=True)
                code=process.wait()
            if code: raise RuntimeError(f'{family}/{task} failed with exit code {code}; inspect {logs}. Existing valid runs are preserved.')
    after=source_hashes();write_json(REPORT_ROOT/'post_training_hashes.json',after)
    if after!=baseline: raise RuntimeError('Bolzano source/processed hashes changed during training.')
    print('ALL REQUESTED CO2 RUNS VERIFIED',flush=True)


if __name__=='__main__': main()
