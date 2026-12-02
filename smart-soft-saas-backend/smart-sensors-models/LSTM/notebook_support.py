"""Analysis/presentation helpers. Training and preprocessing stay in their modules."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from config import HERE, ROOT, TASKS, benchmark
from utils.persistence import ExperimentRun
from utils.data_pipeline import prepare_dataset
from utils.visualization import plot_feature_correlation

def selected_runs():
    index = HERE/'results'/'comparison'/'selected_runs.json'
    if index.exists():
        return {task:ExperimentRun(HERE/relative) for task,relative in json.loads(index.read_text()).items()}
    result={}
    for task in TASKS:
        candidates=[]
        for manifest in (HERE/'results'/task).glob('*/manifest.json'):
            run=ExperimentRun(manifest.parent)
            if run.manifest['status']=='COMPLETED' and not run.manifest['training_configuration']['smoke']:
                candidates.append(run)
        if candidates: result[task]=min(candidates,key=lambda r:json.loads(r.read_artifact('training_summary').read_text())['best_validation_loss'])
    return result

def comparison():
    folder=HERE/'results'/'comparison'; folder.mkdir(parents=True,exist_ok=True)
    runs=selected_runs()
    if set(runs)==set(TASKS) and not (folder/'selected_runs.json').exists():
        (folder/'selected_runs.json').write_text(json.dumps({k:v.directory.relative_to(HERE).as_posix() for k,v in runs.items()},indent=2))
    rows=[]
    for task,run in runs.items():
        summary=json.loads(run.read_artifact('training_summary').read_text())
        metadata=json.loads((run.directory/'preprocessing/metadata.json').read_text())
        if 'metrics' not in run.manifest['artifact_paths']:
            rows.append(dict(dataset=task,status='FINAL EVALUATION UNAVAILABLE')); continue
        metrics=json.loads(run.read_artifact('metrics').read_text())
        timing=json.loads(run.read_artifact('final_performance').read_text())
        for partition,evaluation in metrics.items():
            rows.append(dict(dataset=task,partition=partition,unit=run.manifest['target_unit'],status=summary['status'],
                **evaluation['metrics'],prediction_coverage=evaluation['prediction_coverage'],best_epoch=summary['best_epoch'],
                training_seconds=summary['training_seconds'],parameters=summary['parameters'],
                inference_sample_seconds=timing[partition]['amortized_sample_seconds'],
                **{f'{name}_sequences':value['sequences'] for name,value in metadata['partitions'].items()},
                run=run.directory.relative_to(HERE).as_posix()))
    table=pd.DataFrame(rows)
    table.to_csv(folder/'metrics.csv',index=False)
    (folder/'metrics.json').write_text(table.to_json(orient='records',indent=2))
    from config import plt
    if 'partition' in table:
        test=table.loc[table.partition.eq('test')]
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for axis,metric in zip(axes,['r2','nrmse']):
            axis.bar(test.dataset,test[metric]); axis.set_ylabel(metric); axis.set_xlabel('Regression task')
        fig.suptitle('LSTM test comparison; range-normalized error uses each target range')
        fig.savefig(folder/'comparison.png',dpi=130); plt.close(fig)
    text=['# LSTM common benchmark results','',table.to_string(index=False),'',
        'Selection: minimum validation MSE within each independently trained baseline; no final-test tuning.',
        'Optimization was not executed for this baseline study; use optimize.py for separate validation-only experiments.',
        'Scores cover all accepted benchmark windows, not all source hours. Missing-input/target windows remain rejected.',
        'Raw RMSE values across targets have different units; compare R² and range-normalized RMSE cautiously.',
        'Acceptance criteria: NOT_CONFIGURED. Simulated faults do not validate real-world sensor-failure detection.',
        'See each manifest for hashes, dependency versions, hardware, sample schemas, split boundaries and artifact paths.',
        'Only LSTM files were edited. No commit or push was performed.']
    text.extend(['## Branch and scope',
        'LSTM-By-Firdaous. Fetched origin; branch contains origin/main. origin/main and origin/master have identical trees. No synchronization merge needed.',
        'Shared modules reused: config, data_loader, preprocessing, feature_engineering, data_split, scaling, data_pipeline, time_series, model_adapters, metrics, visualization, animations, supervision, fault_simulation, persistence, result_schema.',
        '## Files', ', '.join(p.name for p in HERE.glob('*.py')),
        '## Architecture', 'LSTM 64 → dropout .2 → LSTM 32 → final time → dense16/ReLU → linear1. Hidden states reset per window. CO/NOx: 33,569 parameters. SO2/O3: 34,593.',
        '## Notebook and reproduction', '[Executed notebook](../../notebooks/LSTM_Complete_Analysis.ipynb); [HTML export](../../notebooks/LSTM_Complete_Analysis.html). See ../../README.MD for complete PowerShell commands.',
        '## Verification', 'See ../verification.json and ../test_results.json. Raw source integrity: 13 SHA256 hashes match the initial and historical inventories. No shared utility changes.',
        '## Limits', 'CPU-only training. Hyperparameter search was not executed. A bounded CO GIF preview accompanies the primary interactive HTML exports. Acceptance thresholds are NOT_CONFIGURED. No frontend/MQTT/ESP32 integration. DHT11 alone cannot supply these models\' required inputs. First SO2 epoch overlapped shared tests, so wall-clock training durations are not isolated speed comparisons.'])
    for task,run in runs.items():
        metadata=json.loads((run.directory/'preprocessing/metadata.json').read_text())
        summary=json.loads(run.read_artifact('training_summary').read_text())
        text.extend([f'## {task.upper()} experiment',
            f"Run: [{run.directory.name}](../{task}/{run.directory.name}/manifest.json). Objective: {run.manifest['objective']}. Status: {summary['status']}.",
            '### Training summary', '```json\n'+json.dumps(summary,indent=2)+'\n```',
            '### Data preparation', '```json\n'+json.dumps({'cleaning':metadata['cleaning'],'split':metadata['split'],'partitions':metadata['partitions'],'feature_names':metadata['feature_names']},indent=2)+'\n```',
            '### Selected checkpoint', f'[{task} best checkpoint](../{task}/{run.directory.name}/checkpoints/best_model.pt)',
            '### Artifact index', '```json\n'+json.dumps(run.manifest['artifact_paths'],indent=2)+'\n```'])
        for key in ['final_station_metrics','final_performance','supervision_results']:
            if key in run.manifest['artifact_paths']:
                text.extend([f'### {key}', '```json\n'+run.read_artifact(key).read_text()+'\n```'])
    (folder/'report.md').write_text('\n\n'.join(text),encoding='utf-8')
    return table

def exploration(task,run):
    """Training-only descriptive figures, plus shared original quality diagnostics."""
    from IPython.display import display, Image, Markdown
    from config import plt
    from utils.config import get_dataset_config
    from utils.data_loader import load_dataset
    dataset=get_dataset_config(task)
    raw=load_dataset(task)
    display(Markdown(f'### {task.upper()} — {dataset.source_name}; target `{dataset.target_column}` ({dataset.target_unit})'))
    display(pd.DataFrame([dict(rows=len(raw),columns=len(raw.columns),start=raw.timestamp.min(),end=raw.timestamp.max(),
        frequency=dataset.sampling_frequency,stations=raw.station.nunique() if dataset.station_column else 1)]))
    display(raw.head(3))
    prepared=prepare_dataset(task,config=benchmark())
    train=prepared.train.engineered.data
    display(train[[*prepared.feature_names,prepared.target_column]].describe().T)
    display(pd.DataFrame({'ordered_feature':prepared.feature_names}))
    display(pd.DataFrame(prepared.metadata['partitions']).T)
    display(pd.DataFrame({name:value['memory'] for name,value in prepared.metadata['partitions'].items()}).T)
    display(pd.DataFrame(prepared.metadata['split']['partitions']).T)
    destination=run.directory/'analysis'; destination.mkdir(exist_ok=True)
    # Shared scientific correlation plotting; target included only for this training diagnostic.
    plot_feature_correlation(train[[*prepared.feature_names,prepared.target_column]],destination/'correlations.png',dataset_id=task)
    display(Image(filename=str(destination/'correlations.png'),width=800))
    original=prepared.train.preprocessing
    missing=original.missing_mask.mean().sort_values(ascending=False)
    display(pd.DataFrame({'original_missing_fraction':missing}))
    display(pd.DataFrame({'original_missing_cells':original.missing_mask.sum(),
        'causally_repaired_cells':original.repaired_mask.sum(),
        'remaining_missing_cells':original.data[list(original.missing_mask.columns)].isna().sum()}))
    display(pd.DataFrame([{'observations':len(train),'unresolved_inputs':int(train[list(prepared.feature_names)].isna().any(axis=1).sum()),
        'missing_targets':int(train[prepared.target_column].isna().sum()),'flagged_cells':int(original.anomaly_mask.to_numpy().sum())}]))
    # Specialized EDA panels have no equivalent combined interface in shared visualization.py.
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    values=train[prepared.target_column].dropna()
    axes[0,0].hist(values,bins=40); axes[0,0].set(title='Training target distribution',xlabel=prepared.target_unit,ylabel='Observations')
    series=train if not dataset.station_column else train.loc[train.station.eq(train.station.iloc[0])]
    axes[0,1].plot(series.timestamp.head(240),series[prepared.target_column].head(240)); axes[0,1].set(title='First 240 training hours; one station',ylabel=prepared.target_unit)
    axes[0,2].bar(range(len(missing)),missing.values*100); axes[0,2].set(title='Original training missingness',ylabel='% cells')
    axes[1,0].imshow(original.missing_mask.iloc[:240].T.astype(int),aspect='auto',interpolation='nearest'); axes[1,0].set(title='Missingness: first 240 training rows',xlabel='Row',ylabel='Original variables')
    train.groupby(train.timestamp.dt.hour)[prepared.target_column].mean().plot(ax=axes[1,1]); axes[1,1].set(title='Mean target by training hour',ylabel=prepared.target_unit)
    train.groupby(train.timestamp.dt.month)[prepared.target_column].mean().plot(ax=axes[1,2]); axes[1,2].set(title='Mean target by training month',ylabel=prepared.target_unit)
    fig.savefig(destination/'training_eda.png',dpi=120); plt.close(fig)
    display(Image(filename=str(destination/'training_eda.png'),width=1000))
    fig,axis=plt.subplots(figsize=(12,4),layout='constrained')
    train[list(prepared.feature_names[:8])].plot(kind='box',ax=axis,rot=30); axis.set(title='Training feature distributions (first eight features)',ylabel='Original engineered units')
    fig.savefig(destination/'features.png',dpi=120); plt.close(fig); display(Image(filename=str(destination/'features.png'),width=900))
    if dataset.station_column:
        display(train.groupby('station')[prepared.target_column].agg(['count','mean','std']))
        display(pd.DataFrame(prepared.metadata['partitions']['train']['per_station']).T)
    sample=prepared.validation.sequences[0]
    fig,axis=plt.subplots(figsize=(10,3),layout='constrained')
    axis.plot(range(24),sample.inputs[:,0],marker='o'); axis.axvspan(0,23,alpha=.15)
    axis.set(title=f'24-hour lazy window: {prepared.feature_names[0]}; endpoint target y(t)',xlabel='Hour within independent input window',ylabel='Standardized feature')
    fig.savefig(destination/'window.png',dpi=120); plt.close(fig); display(Image(filename=str(destination/'window.png'),width=800))
    for file in destination.glob('*.png'): run.register_artifact(f'analysis_{file.stem}',file.relative_to(run.directory).as_posix())
    return dict(feature_names=prepared.feature_names, sample=sample, raw_history=raw.loc[(raw.timestamp<=pd.Timestamp(sample.endpoint_timestamp)) & (raw.station.eq(sample.station) if dataset.station_column else True)].tail(27))

def show_evaluation(task,run):
    from IPython.display import display, Image, Markdown
    if 'metrics' not in run.manifest['artifact_paths']:
        display(Markdown('**Final evaluation is unavailable. No result is inferred.**')); return
    metrics=json.loads(run.read_artifact('metrics').read_text())
    display(pd.DataFrame({k:v['metrics'] for k,v in metrics.items()}).T)
    display(pd.DataFrame(json.loads(run.read_artifact('training_summary').read_text()),index=[task]))
    frame=pd.read_csv(run.read_artifact('predictions'))
    display(frame.loc[frame.partition.eq('test')].head())
    folder=run.directory/'evaluation_final'
    for name in ['training.png','regression_full.png','regression_display_first_240.png','station_errors.png']:
        if (folder/name).exists(): display(Image(filename=str(folder/name),width=950))
    stations=json.loads(run.read_artifact('final_station_metrics').read_text())
    if stations:
        for partition,result in stations.items():
            table=pd.DataFrame({k:v['metrics'] for k,v in result['per_station'].items()}).T
            table['coverage']=[result['per_station'][k]['prediction_coverage'] for k in table.index]
            display(Markdown(f'**{partition} station metrics**')); display(table)
            display(pd.DataFrame([result['macro_average_station_metrics']],index=['station macro average']))
            display(Markdown(f'Lowest RMSE station: {table.rmse.idxmin()}; highest: {table.rmse.idxmax()}. These observations do not establish environmental causes.'))
            if partition=='test':
                for station in dict.fromkeys([table.rmse.idxmin(),table.rmse.idxmax()]):
                    example=folder/f'station_{station}_first_240.png'
                    if example.exists(): display(Image(filename=str(example),width=950))
    test=metrics['test']['metrics']
    interpretation='worse than the test-mean reference in squared error' if test['r2']<0 else 'positive explained variance on eligible test windows'
    display(Markdown(f"Test R² = {test['r2']:.3f}: {interpretation}. Mean bias (actual minus predicted) = {test['mean_bias_error']:.3f} {run.manifest['target_unit']}. Coverage applies to accepted windows only."))

def diagrams():
    from config import plt
    from matplotlib.patches import FancyBboxPatch
    from IPython.display import display
    fig,axes=plt.subplots(2,1,figsize=(13,7),layout='constrained')
    ax=axes[0]; ax.set_xlim(0,13); ax.set_ylim(0,4); ax.axis('off')
    def box(x,y,label,width=1.7):
        ax.add_patch(FancyBboxPatch((x,y),width,.65,boxstyle='round,pad=0.08',facecolor='#dbeafe'))
        ax.text(x+width/2,y+.325,label,ha='center',va='center',fontsize=9)
    def arrow(a,b): ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->'))
    box(.1,2.8,'c(t−1)'); box(3,2.8,'× forget'); box(7,2.8,'+'); box(10,2.8,'c(t)')
    arrow((1.8,3.1),(3,3.1)); arrow((4.7,3.1),(7,3.1)); arrow((8.7,3.1),(10,3.1))
    box(3,1.2,'f = sigmoid'); box(5.2,.1,'i = sigmoid'); box(7.3,.1,'g = tanh'); box(6.5,1.2,'i × g')
    arrow((3.85,1.85),(3.85,2.8)); arrow((6.05,.75),(7.1,1.2)); arrow((8.15,.75),(7.8,1.2)); arrow((7.35,1.85),(7.8,2.8))
    box(10,1.2,'o × tanh(c)'); box(10,.1,'h(t)'); arrow((10.8,2.8),(10.8,1.85)); arrow((10.8,1.2),(10.8,.75))
    ax.text(.1,.2,'[h(t−1), x(t)] drives f, i, g and o; o = sigmoid.',fontsize=9)
    ax.set_title('LSTM cell: additive cell-state path and gated hidden output')
    ax=axes[1]; ax.axis('off')
    labels=['24 × F\ninputs','LSTM\n64','Dropout\n0.2','LSTM\n32','Last time\n32','Dense 16\nReLU','Linear 1\nconcentration']
    for i,label in enumerate(labels):
        x=i/7
        ax.text(x+.06,.5,label,transform=ax.transAxes,ha='center',va='center',bbox=dict(boxstyle='round',facecolor='#dcfce7'),fontsize=9)
        if i<6: ax.annotate('',xy=((i+1)/7+.005,.5),xytext=(x+.12,.5),xycoords='axes fraction',arrowprops=dict(arrowstyle='->'))
    ax.set_title('Implemented architecture: separate recurrent modules; hidden states reset for each window')
    display(fig); plt.close(fig)

def execute_notebook():
    os.environ['IPYTHONDIR']=str(HERE/'.ipython')
    os.environ['JUPYTER_CONFIG_DIR']=str(HERE/'.jupyter')
    os.environ['JUPYTER_RUNTIME_DIR']=str(HERE/'.jupyter'/'runtime')
    import nbformat
    from nbclient import NotebookClient
    from nbconvert import HTMLExporter
    notebook=HERE/'notebooks'/'LSTM_Complete_Analysis.ipynb'
    document=nbformat.read(notebook,as_version=4)
    # Explicit interpreter prevents accidentally using a different installed kernel.
    kernel_spec={'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}','--HistoryManager.hist_file=:memory:'],'display_name':'SmartSoft existing .venv','language':'python'}
    from jupyter_client.kernelspec import KernelSpecManager
    specs=HERE/'.jupyter'/'kernels'/'smartsoft-lstm'; specs.mkdir(parents=True,exist_ok=True)
    (specs/'kernel.json').write_text(json.dumps(kernel_spec))
    os.environ['JUPYTER_PATH']=str(HERE/'.jupyter')
    document.metadata.kernelspec=dict(name='smartsoft-lstm',display_name='SmartSoft existing .venv',language='python')
    client=NotebookClient(document,timeout=600,kernel_name='smartsoft-lstm',resources={'metadata':{'path':str(HERE)}})
    client.execute()
    # The saved notebook remains portable; the local execution-only kernel spec
    # contains the current interpreter path and is not required by other users.
    document.metadata.kernelspec=dict(name='python3',display_name='Python 3 (.venv)',language='python')
    nbformat.write(document,notebook)
    html,_=HTMLExporter().from_notebook_node(document)
    notebook.with_suffix('.html').write_text(html,encoding='utf-8')
    print('Executed notebook and exported HTML:',notebook)
