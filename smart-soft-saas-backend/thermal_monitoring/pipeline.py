"""Thermal workflow: reuse shared contracts, team architectures and measured data only."""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import time
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from utils.config import PROJECT_ROOT, ASSET_ROOT, get_dataset_config, FeatureEngineeringConfig, TimeSeriesConfig
from utils.preprocessing import clean_dataset
from utils.data_loader import load_dataset
from utils.feature_engineering import FeatureEngineer
from utils.data_split import split_chronologically
from utils.time_series import IndexedSequenceDataset
from utils.metrics import evaluate_regression
from utils.persistence import create_experiment, ExperimentRun
from utils.supervision import SupervisionConfig, SensorSupervisor, evaluate_fault_events
from utils.fault_simulation import inject_fault
from .storage import CANDIDATE_FEATURES, write_json
from app_environment import project_path

MODULE=Path(__file__).resolve().parent
ARTIFACTS=ASSET_ROOT/'smart-soft-saas-backend/thermal_monitoring/artifacts'
REPORTS=ASSET_ROOT/'smart-soft-saas-backend/thermal_monitoring/reports/pipeline'
SOURCE=get_dataset_config('thermal').source_path
SEQUENCE=15
FAULTS=('spike','offset','drift','frozen','missing','disconnection')


def team_module(family):
    name='thermal_team_'+family
    import sys
    if name not in sys.modules:
        path=PROJECT_ROOT/'smart-soft-saas-backend/smart-sensors-models'/family.upper()/'model.py'
        spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec)
        sys.modules[name]=mod;spec.loader.exec_module(mod)
    return sys.modules[name]


def network(family,n_features,sequence=SEQUENCE,parameters=None):
    parameters=parameters or {}
    if family=='mlp':return team_module('mlp').GasMLP(n_features*sequence,tuple(parameters.get('hidden_dims',(32,16))))
    if family=='cnn':return team_module('cnn').GasCNN(n_features,sequence,tuple(parameters.get('conv_channels',(16,24))))
    m=team_module('lstm');config={'input_size':n_features,'hidden_size':16,'second_hidden_size':8,'dense_size':8,'dropout':.1,'recurrent_layers':1}
    config.update(parameters)
    return m.LSTMRegressor(m.ModelConfig(**config))


def architecture_parameters(family,model):
    if family=='linear':return model.get_params()
    if family=='mlp':return {'input_dim':model.input_dim,'hidden_dims':[m.out_features for m in model.network if isinstance(m,torch.nn.Linear)][:-1]}
    if family=='cnn':return {'n_features':model.n_features,'window_size':model.window_size,'conv_channels':list(model.conv_channels)}
    return model.configuration()


def tensor_inputs(family,x):
    t=torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float32)
    return t.flatten(1) if family=='mlp' else t.transpose(1,2) if family=='cnn' else t


def load_data():
    f=load_dataset('thermal')
    metadata=json.loads(SOURCE.with_suffix('.metadata.json').read_text())
    if not f.timestamp.is_monotonic_increasing or f.timestamp.duplicated().any():raise ValueError('Non-unique/non-chronological acquisition')
    f,_=clean_dataset(f,'thermal')
    f.loc[~f.sensor_status.eq('VALID'),'temperature_c']=np.nan
    return f,metadata


def audit_data(f,m):
    delta=f.timestamp.diff().dt.total_seconds()
    gaps=f.loc[delta>3,['timestamp','elapsed_seconds']].copy();gaps['gap_seconds']=delta[delta>3]
    missing=f.temperature_c.isna()
    runs=(missing!=missing.shift()).cumsum()
    intervals=[]
    for _,g in f[missing].groupby(runs[missing]):
        intervals.append({'start':g.timestamp.iloc[0].isoformat(),'end':g.timestamp.iloc[-1].isoformat(),'rows':len(g)})
    return {'rows':len(f),'expected':m['theoretical_rows'],'uncollected':m['theoretical_rows']-len(f),
            'valid_targets':int(f.temperature_c.notna().sum()),'missing_targets':int(missing.sum()),
            'status_counts':f.sensor_status.value_counts().to_dict(),'missing_intervals':intervals,
            'large_gaps':gaps.astype({'timestamp':str}).to_dict('records'),
            'gap_missing_estimate':int(sum(max(0,round(x/2)-1) for x in delta[delta>3])),
            'hardware_missing':f[CANDIDATE_FEATURES].isna().sum().to_dict(),
            'timestamp_inconsistencies':int((~f.timestamp_consistent).sum()),
            'duplicate_valid_uptimes':int(f[f.sensor_status.eq('VALID')].duplicated(['uptime_ms']).sum()),
            'sync_ms':f.synchronization_delta_ms.describe().to_dict(),
            'sampling_seconds':delta.describe().to_dict(),
            'raw_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            'placement':m.get('sensor_placement','NOT RECORDED')}


def feature_config(history):
    return FeatureEngineeringConfig(hour=False,day_of_week=False,month=False,wind_direction=False,
        lag_features=True,lags=(1,history),rolling_statistics=True,rolling_windows=(history,),
        rolling_stats=('mean','std'),rolling_min_periods=history,rolling_std_ddof=0,rate_of_change=True)


def engineer_frame(f,history,engineer=None):
    engineer=engineer or FeatureEngineer('thermal',feature_config(history)).fit(f)
    result=engineer.transform(f);out=result.data.copy();names=list(result.feature_names)
    segments=(f.timestamp.diff().dt.total_seconds().sub(2).abs().gt(1)|f.timestamp.diff().isna()).cumsum()
    for col in CANDIDATE_FEATURES:
        name=col+'_trend_causal_per_second'
        out[name]=np.nan
        for _,g in f.groupby(segments,sort=False):
            elapsed=(g.timestamp.shift(1)-g.timestamp.shift(history)).dt.total_seconds()
            out.loc[g.index,name]=(g[col].shift(1)-g[col].shift(history))/elapsed
        names.append(name)
    return out,names


def prepare(f):
    splits=split_chronologically(f,'thermal',TimeSeriesConfig(sampling_frequency='2s',forward_fill_limit=0))
    frames=splits.frames
    trials=[];candidates={}
    for history in (15,30,60,150):
        eng=FeatureEngineer('thermal',feature_config(history)).fit(frames['train'])
        a,names=engineer_frame(frames['train'],history,eng);b,_=engineer_frame(frames['validation'],history,eng)
        candidates[history]=(a,b,names)
    common_validation=np.logical_and.reduce([np.isfinite(b[names]).all(axis=1)&b.temperature_c.notna() for a,b,names in candidates.values()])
    for history,(a,b,names) in candidates.items():
        va=np.isfinite(a[names]).all(axis=1)&a.temperature_c.notna();vb=np.isfinite(b[names]).all(axis=1)&b.temperature_c.notna()
        vb &= common_validation
        scale=StandardScaler().fit(a.loc[va,names]);probe=LinearRegression().fit(scale.transform(a.loc[va,names]),a.loc[va,'temperature_c'])
        pred=probe.predict(scale.transform(b.loc[vb,names]))
        trials.append({'history_observations':history,'history_seconds':history*2,'validation_rmse':float(np.sqrt(np.mean((pred-b.loc[vb,'temperature_c'])**2))),'train_rows':int(va.sum()),'validation_rows':int(vb.sum())})
    history=min(trials,key=lambda x:x['validation_rmse'])['history_observations']
    eng=FeatureEngineer('thermal',feature_config(history)).fit(frames['train'])
    engineered={name:engineer_frame(part,history,eng)[0] for name,part in frames.items()}
    names=engineer_frame(frames['train'],history,eng)[1]
    valid=np.isfinite(engineered['train'][names]).all(axis=1)
    scaler=StandardScaler().fit(engineered['train'].loc[valid,names])
    target_scaler=StandardScaler().fit(frames['train'][['temperature_c']].dropna())
    batches={};counts={}
    for name,part in engineered.items():
        p=part.copy();original=p.temperature_c.copy()
        p[names]=scaler.transform(p[names]);p['temperature_c']=(p.temperature_c-target_scaler.mean_[0])/target_scaler.scale_[0]
        seq=IndexedSequenceDataset(p,names,'temperature_c',dataset_id='thermal',partition_name=name,
                                  window_size=SEQUENCE,sampling_frequency='2s',original_targets=original)
        batches[name]=seq.materialize();counts[name]={'raw_rows':len(p),'windows':len(seq),'rejections':seq.rejection_counts,
            'observed_start':part.timestamp.min().isoformat(),'observed_end':part.timestamp.max().isoformat()}
    return {'batches':batches,'scaler':scaler,'target_scaler':target_scaler,'history':history,'feature_names':names,
            'engineer':eng,'selection':trials,'split':splits.metadata,'counts':counts,
            'policy':'Train-only scaling; no target fill; no clipping/deleting peaks; no hardware imputation; reject nonfinite input windows; reset feature/sequence history at partition boundaries and gaps outside 1-3s.'}


def predict_model(model,family,x):
    if family=='linear':return model.predict(x.reshape(len(x),-1))
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(tensor_inputs(family,x[i:i+256])).numpy() for i in range(0,len(x),256)])


def train_models(prepared,epochs=25):
    torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    data=prepared['batches'];tr=data['train'];va=data['validation']
    models={};histories={};times={};validation={}
    for family in ('linear','mlp','cnn','lstm'):
        start=time.perf_counter();history=[]
        if family=='linear':model=LinearRegression().fit(tr.inputs.reshape(len(tr.targets),-1),tr.targets)
        else:
            torch.manual_seed(42);model=network(family,len(prepared['feature_names']));optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            best=float('inf');bad=0;state=None
            for epoch in range(epochs):
                model.train();losses=[]
                # Chronological batches, no random time-series split/shuffle.
                for lo in range(0,len(tr.targets),128):
                    optimizer.zero_grad();pred=model(tensor_inputs(family,tr.inputs[lo:lo+128]));y=torch.as_tensor(tr.targets[lo:lo+128],dtype=torch.float32)
                    loss=torch.nn.functional.mse_loss(pred,y);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();losses.append(float(loss.detach()))
                vp=predict_model(model,family,va.inputs);vl=float(np.mean((vp-va.targets)**2));history.append({'epoch':epoch+1,'train_loss':float(np.mean(losses)),'validation_loss':vl})
                if vl<best-1e-5:best=vl;state={k:v.detach().clone() for k,v in model.state_dict().items()};bad=0
                else:bad+=1
                if bad>=5:break
            model.load_state_dict(state)
        times[family]=time.perf_counter()-start;models[family]=model;histories[family]=history
        p=predict_model(model,family,va.inputs);validation[family]=float(np.sqrt(np.mean((p-va.targets)**2))*prepared['target_scaler'].scale_[0])
        print(f'{family}: train {times[family]:.2f}s validation RMSE {validation[family]:.4f} C',flush=True)
    recommended=min(validation,key=validation.get) # Frozen before any final test evaluation.
    return {'models':models,'histories':histories,'training_seconds':times,'validation_rmse':validation,'recommended':recommended}


def evaluate_and_save(p,trained):
    ARTIFACTS.mkdir(exist_ok=True);REPORTS.mkdir(parents=True,exist_ok=True)
    metrics={};predictions={};runs={};latencies={};t=p['target_scaler'];mean=float(t.mean_[0]);scale=float(t.scale_[0])
    baseline=float(np.mean(p['batches']['train'].original_targets))
    for family,model in trained['models'].items():
        hp=architecture_parameters(family,model)
        run=create_experiment(family,'thermal',root=ARTIFACTS,objective='Real six-hour DHT11 thermal soft sensor; independent hardware only',model_hyperparameters=hp,training_configuration={'seed':42,'epochs_budget':25,'early_stopping_patience':5,'smoke':False,'device':'cpu'})
        run.manifest.update(feature_names=p['feature_names'],window_size=SEQUENCE,prediction_horizon=0,sampling_frequency='2s',
            split_boundaries=p['split'],preprocessing_configuration={'policy':p['policy']},feature_configuration={'history':p['history'],'cadence_seconds':2},scaling_configuration={'method':'standard','scope':'train_only'})
        run._manifest_write();run.set_status('RUNNING')
        prep={k:p[k] for k in ['scaler','target_scaler','history','feature_names','policy']}
        run.save_joblib(prep,'preparation.joblib',key='preparation')
        if family=='linear':run.save_joblib(model,'model.joblib',key='model')
        else:run.save_torch_checkpoint(model.state_dict(),architecture_configuration={'family':family,'feature_count':len(p['feature_names']),'sequence':SEQUENCE,'parameters':hp})
        records=[];metrics[family]={};predictions[family]={}
        for partition,b in p['batches'].items():
            yp=predict_model(model,family,b.inputs)*scale+mean
            evaluation=evaluate_regression(b.original_targets,yp,target_unit='C',dataset_id='thermal',sample_ids=b.sample_ids)
            metrics[family][partition]=evaluation;predictions[family][partition]=yp
            records.append(pd.DataFrame({'timestamp':pd.to_datetime(b.target_timestamps,utc=True),'actual':b.original_targets,'predicted':yp,'partition':partition,'sample_id':b.sample_ids}))
        frame=pd.concat(records,ignore_index=True);path=run.directory/'thermal_predictions.csv';frame.to_csv(path,index=False);run.register_artifact('thermal_predictions',path.name)
        run.save_metrics(metrics[family]);run.save_json('history','training_history.json',trained['histories'][family])
        run.save_json('timing','timing.json',{'training_seconds':trained['training_seconds'][family]})
        run.set_status('COMPLETED');runs[family]=str(run.directory)
        # Verify the independently loaded checkpoint/scalers reproduce predictions.
        loaded=load_bundle(run.directory);check=infer_bundle(loaded,p['batches']['test'].inputs,scaled=True)
        np.testing.assert_allclose(check,predictions[family]['test'],rtol=1e-5,atol=1e-5)
        start=time.perf_counter()
        for _ in range(10):infer_bundle(loaded,p['batches']['test'].inputs[:1],scaled=True)
        latencies[family]=(time.perf_counter()-start)*1000/10
    deployment={'recommended':trained['recommended'],'selection_basis':'Lowest validation RMSE, chosen before test evaluation; measured latency reported independently.',
        'runs':runs,'feature_history':p['history'],'sequence_observations':SEQUENCE,'feature_names':p['feature_names'],
        'metrics':metrics,'validation_rmse':trained['validation_rmse'],'training_seconds':trained['training_seconds'],'inference_latency_ms':latencies,
        'baseline':{partition:evaluate_regression(b.original_targets,np.full(len(b.targets),baseline),target_unit='C',dataset_id='thermal') for partition,b in p['batches'].items()},
        'raw_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'limitations':'One six-hour session, unrecorded sensor placement; does not establish other-day/computer/position/environment generalization.'}
    selected=trained['recommended'];res=p['batches']['validation'].original_targets-predictions[selected]['validation']
    cfg=SupervisionConfig(residual_threshold=max(2.,float(np.quantile(np.abs(res),.995))),
        warmup_observations=3,persistence_observations=2,recovery_observations=3,frozen_observations=150,
        frozen_tolerance=0,spike_threshold=5,timeout_hours=6/3600,reference_scope='validation',sampling_seconds=2,sampling_tolerance_seconds=1)
    deployment['supervision']=asdict(cfg);write_json(ARTIFACTS/'deployment.json',deployment)
    write_json(REPORTS/'training_summary.json',deployment)
    return deployment,predictions


def load_bundle(directory=None):
    torch.set_num_threads(2)
    if directory is None:
        deployment=json.loads((ARTIFACTS/'deployment.json').read_text());directory=deployment['runs'][deployment['recommended']]
    directory=project_path(directory,ASSET_ROOT)
    if not directory.is_relative_to(ARTIFACTS.resolve()):raise ValueError('Untrusted thermal model directory')
    run=ExperimentRun(directory);prep=run.load_joblib('preparation');family=run.manifest['model_id']
    if family=='linear':model=run.load_joblib('model')
    else:
        model=network(family,len(prep['feature_names']),run.manifest['window_size'],run.manifest.get('model_hyperparameters'));model.load_state_dict(run.load_torch_checkpoint()['state_dict']);model.eval()
    return {'run':run,'family':family,'model':model,'preparation':prep}


def infer_bundle(bundle,x,scaled=True):
    """Predict from already engineered/scaled windows; use ThermalRuntime for raw rows."""
    if not scaled:raise ValueError('Provide engineered, standardized windows or use ThermalRuntime.')
    p=bundle['preparation'];yp=predict_model(bundle['model'],bundle['family'],x)
    return yp*p['target_scaler'].scale_[0]+p['target_scaler'].mean_[0]

def fault_analysis(frame,prepared,deployment,predictions):
    from .runtime import ThermalRuntime
    test=prepared['batches']['test'];family=deployment['recommended']
    times=pd.to_datetime(test.target_timestamps,utc=True)
    held=frame.set_index('timestamp').loc[times].reset_index().copy();held['partition']='test'
    held['timestamp']=times;held['temperature_c']=test.original_targets
    estimates=predictions[family]['test'];results={};scenarios={}
    for fault in FAULTS:
        injected=inject_fault(held,column='temperature_c',fault_type=fault,start=held.timestamp.iloc[150],
                             duration_seconds=600,magnitude=8,partition='test',allow_test_partition=True)
        runtime=ThermalRuntime(deployment=deployment);records=[]
        for i,row in enumerate(injected.modified.to_dict('records')):
            if injected.fault_mask.iloc[i] and fault in ('missing','disconnection'):
                row['sensor_status']='DISCONNECTED' if fault=='disconnection' else 'MISSING'
                row['mqtt_connected']=fault!='disconnection';row['humidity_pct']=None
            records.append(runtime.update(row,prediction_override=float(estimates[i])))
        records=pd.DataFrame(records)
        records['timestamp']=pd.to_datetime(records.timestamp,utc=True)
        events=evaluate_fault_events(times,injected.fault_mask,records.alarm,
            output_available=records.output_temperature_c.notna(),soft_sensor_available=records.estimated_temperature_c.notna(),
            sampling_seconds=2,sampling_tolerance_seconds=1)
        mask=injected.fault_mask.to_numpy()
        observed_end=times[np.flatnonzero(mask)[-1]]+pd.Timedelta(seconds=2)
        recovered=records.loc[(records.timestamp>=observed_end)&records.operating_mode.eq('physical'),'timestamp']
        recovery_seconds=float((recovered.iloc[0]-observed_end).total_seconds()) if len(recovered) else None
        reconstruction=evaluate_regression(test.original_targets[mask],records.loc[mask,'output_temperature_c'].to_numpy(),target_unit='C',dataset_id='thermal')
        results[fault]={'events':events,'reconstruction':reconstruction,'synthetic_injection':True,
            'not_confirmed_real_sensor_failure':True,'fault_type':fault,'injection':injected.event,
            'detection_delay_seconds':None if events['mean_detection_delay_hours'] is None else events['mean_detection_delay_hours']*3600,
            'physical_mode_recovery_seconds':recovery_seconds,
            'identification':'Availability faults distinguished; statistical evidence is candidate-only, no six-class identification claim.'}
        scenarios[fault]=records.assign(actual=test.original_targets,injected_measurement=injected.modified.temperature_c.to_numpy(),synthetic_fault_mask=mask)
        scenarios[fault].to_csv(REPORTS/f'fault_{fault}.csv',index=False)
    write_json(REPORTS/'fault_results.json',results)
    return results,scenarios


def eda_figures(frame):
    import matplotlib.pyplot as plt
    import seaborn as sns
    REPORTS.mkdir(parents=True,exist_ok=True)
    saved=[]
    def save(name):
        plt.tight_layout();plt.savefig(REPORTS/(name+'.png'),dpi=130);saved.append(name);plt.show()
    frame[CANDIDATE_FEATURES+['temperature_c']].hist(bins=35,figsize=(15,10));save('distributions')
    plt.figure(figsize=(14,4));plt.plot(frame.timestamp,frame.temperature_c,lw=.8);plt.ylabel('Physical DHT11 temperature (C)');plt.title('Six-hour thermal evolution; gaps retained');save('temperature_evolution')
    axes=frame.set_index('timestamp')[CANDIDATE_FEATURES].plot(subplots=True,figsize=(14,16),legend=True);save('hardware_evolution')
    plt.figure(figsize=(13,7));sns.heatmap(frame[CANDIDATE_FEATURES+['temperature_c']].corr(),cmap='coolwarm',center=0);plt.title('Full-session descriptive Pearson correlation (not feature selection)');save('correlation')
    fig,axes=plt.subplots(2,5,figsize=(16,7))
    for ax,col in zip(axes.flat,CANDIDATE_FEATURES):ax.scatter(frame[col],frame.temperature_c,s=2,alpha=.12);ax.set_xlabel(col);ax.set_ylabel('DHT11 C')
    save('feature_target_scatter')
    frame[CANDIDATE_FEATURES+['temperature_c','humidity_pct']].isna().mean().mul(100).plot.bar(figsize=(13,4));plt.ylabel('Missing %');save('missingness')
    return saved


def lag_analysis(frame,training_end):
    # Training only: exploratory lags cannot inspect the final test labels for selection.
    f=frame[frame.timestamp<training_end].copy();rows=[]
    segments=(f.timestamp.diff().dt.total_seconds().sub(2).abs().gt(1)|f.timestamp.diff().isna()).cumsum()
    for col in CANDIDATE_FEATURES:
        for lag in (0,15,30,60,150):
            past=f.groupby(segments)[col].shift(lag)
            rows.append({'feature':col,'lag_seconds':lag*2,'pearson':past.corr(f.temperature_c),'spearman':past.corr(f.temperature_c,method='spearman')})
    return pd.DataFrame(rows)


def evaluation_figures(prepared,trained,deployment,predictions,scenarios):
    import matplotlib.pyplot as plt
    data=prepared['batches']['test'];x=pd.to_datetime(data.target_timestamps,utc=True);actual=data.original_targets
    rows=[]
    for family in trained['models']:
        metrics=deployment['metrics'][family]['test']['metrics']
        rows.append({'model':family,**metrics,'training_seconds':deployment['training_seconds'][family],
                     'latency_ms':deployment['inference_latency_ms'][family],'validation_rmse':deployment['validation_rmse'][family]})
    table=pd.DataFrame(rows).set_index('model');table.to_csv(REPORTS/'model_comparison.csv')
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for ax,family in zip(axes.flat,trained['models']):
        yp=predictions[family]['test'];ax.plot(x,actual,label='Physical',lw=.8);ax.plot(x,yp,label=family,lw=.8);ax.legend();ax.set_ylabel('C')
    plt.tight_layout();plt.savefig(REPORTS/'prediction_timeseries.png',dpi=130);plt.show()
    fig,axes=plt.subplots(2,4,figsize=(17,7))
    for j,family in enumerate(trained['models']):
        yp=predictions[family]['test'];axes[0,j].scatter(actual,yp,s=3,alpha=.3);axes[0,j].set_title(family);axes[0,j].set_xlabel('Actual C');axes[0,j].set_ylabel('Predicted C');axes[1,j].hist(actual-yp,bins=35);axes[1,j].set_xlabel('Actual - estimated C')
    plt.tight_layout();plt.savefig(REPORTS/'scatter_residuals.png',dpi=130);plt.show()
    plt.figure(figsize=(14,4))
    for family in trained['models']:plt.plot(x,actual-predictions[family]['test'],label=family,lw=.7)
    plt.legend();plt.ylabel('Residual C');plt.tight_layout();plt.savefig(REPORTS/'residual_evolution.png',dpi=130);plt.show()
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,family in zip(axes,('mlp','cnn','lstm')):
        h=pd.DataFrame(trained['histories'][family]);ax.plot(h.epoch,h.train_loss,label='Train');ax.plot(h.epoch,h.validation_loss,label='Validation');ax.set_title(family);ax.legend()
    plt.tight_layout();plt.savefig(REPORTS/'learning_curves.png',dpi=130);plt.show()
    table[['mae','rmse','validation_rmse']].plot.bar(figsize=(10,4));plt.ylabel('C');plt.tight_layout();plt.savefig(REPORTS/'model_comparison.png',dpi=130);plt.show()
    for fault,records in scenarios.items():
        plt.figure(figsize=(13,4));plt.plot(records.timestamp,records.actual,label='Original ground truth');plt.plot(records.timestamp,records.injected_measurement,label='Synthetic sensor fault',alpha=.6);plt.plot(records.timestamp,records.output_temperature_c,label='Supervised output',lw=.9)
        plt.title(f'SIMULATED {fault} on held-out copy');plt.ylabel('C');plt.legend();plt.tight_layout();plt.savefig(REPORTS/f'fault_{fault}.png',dpi=130);plt.show()
    return table
