"""Post-training CO2 comparisons, calibrated diagnostics and reproducible notebook."""
from dataclasses import asdict
from datetime import datetime,timezone
import json
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd

from utils.bolzano import REPORT_ROOT,source_hashes,SOURCES
from utils.config import PROJECT_ROOT,get_dataset_config
from utils.data_pipeline import prepare_dataset
from utils.metrics import measure_execution
from utils.persistence import read_predictions
from utils.supervision import SensorSupervisor,SupervisionConfig,calibrate_residual_reference,evaluate_fault_events
from utils.fault_simulation import inject_fault
from utils.animations import animate_supervision,export_html
from utils.visualization import _plt,_save
from model_bridge import create_predictor,replay_history,inference_context_rows
from local_training import canonical_predictions,write_json
from web_api import find_run


def train_predictions(engine,prepared,family):
    if family!='linear': return canonical_predictions(engine.model,prepared,family,'train',256)
    from utils.model_adapters import adapt_for_model
    records=[]
    for batch in adapt_for_model(prepared.train,'linear').iter_batches(512):
        values=engine.model.predict(batch.inputs.astype(np.float64))
        if prepared.config.scale_target: values=prepared.scaler.inverse_transform_target(values)
        records.append(pd.DataFrame({'timestamp':batch.target_timestamps,'actual':batch.original_targets,'predicted':values}))
    return pd.concat(records,ignore_index=True)


def supervision(run,prepared,engine,family,*,figures):
    if 'co2_supervision_calibration' in run.manifest['artifact_paths']:
        config=SupervisionConfig(**json.loads(run.read_artifact('co2_supervision_calibration').read_text())['configuration'])
    else:
        train=train_predictions(engine,prepared,family)
        residuals=train.actual.to_numpy()-train.predicted.to_numpy()
        reference=calibrate_residual_reference(residuals,partition='train')
        config=SupervisionConfig(reference_mean=reference['reference_mean'],reference_std=reference['reference_std'],
            reference_scope='train',cusum_k=.5,cusum_h=5,residual_threshold=max(100.,float(np.quantile(np.abs(residuals),.99))),
            spike_threshold=200.,frozen_observations=4,drift_threshold_per_hour=max(25.,reference['reference_std']*.1),
            warmup_observations=3,persistence_observations=2,recovery_observations=3)
        run.save_json('co2_supervision_calibration','supervision/calibration.json',{
            'configuration':asdict(config),'reference':reference,'sensor_precision_floor_ppm':100,
            'threshold_policy':'Training residual 99th absolute quantile with 100 ppm monitor-precision floor. k/h, drift and duration settings are illustrative diagnostics, not validated operational limits.',
            'health_related_concentration_alerts':'NOT_CONFIGURED; separate from sensor-fault evidence.',
            'training_scope_only':True})
    if not figures or 'co2_supervision_results' in run.manifest['artifact_paths']: return
    values=read_predictions(run);values=values[values.partition.eq('validation')].reset_index(drop=True)
    segments=values.timestamp.diff().ne(pd.Timedelta(hours=1)).cumsum()
    groups=[group for _,group in values.groupby(segments)]
    segment=max(groups,key=len).head(120).reset_index(drop=True)
    if len(segment)<48: raise ValueError('Insufficient continuous validation context for controlled supervision.')
    start=segment.timestamp.iloc[24];duration=min(12,len(segment)-36)
    output={}
    for fault in ('spike','offset','drift','frozen','missing','disconnection'):
        injected=inject_fault(segment,column='actual',fault_type=fault,start=start,duration_hours=duration,
                              magnitude=500.,random_seed=42,partition='validation')
        monitor=SensorSupervisor(config)
        records=[monitor.update(timestamp=row.timestamp,measured_value=None if pd.isna(row.actual) else row.actual,
            predicted_value=row.predicted,inputs_available=True,estimate_trusted=bool(row.predicted>=0),
            measurement_received=bool(injected.measurement_received.loc[index]))
            for index,row in injected.modified.iterrows()]
        states=pd.DataFrame(records)
        annotated=injected.modified.copy();annotated['residual']=annotated.actual-annotated.predicted
        for column in states:
            if column=='residual': annotated['supervisor_residual']=states[column].to_numpy()
            elif column!='timestamp': annotated[column]=states[column].to_numpy()
        annotated['absolute_error']=annotated.residual.abs()
        annotated['fault_mask']=injected.fault_mask.to_numpy();annotated['anomaly_flag']=states.alarm.to_numpy()
        folder=run.directory/'supervision';folder.mkdir(exist_ok=True)
        csv=folder/f'{fault}.csv';image=folder/f'{fault}.png';html=folder/f'{fault}.html'
        if not csv.exists() or f'co2_fault_{fault}_csv' not in run.manifest['artifact_paths']: annotated.to_csv(csv,index=False)
        if not image.exists():
            plt=_plt();fig,axes=plt.subplots(2,1,figsize=(14,8),layout='constrained',sharex=True)
            axes[0].plot(segment.timestamp,segment.actual,label='Original measured hourly CO₂')
            axes[0].plot(annotated.timestamp,annotated.actual,label='Fault-injected measurement')
            axes[0].plot(annotated.timestamp,annotated.predicted,label='Real trained estimate')
            axes[0].set_ylabel('CO₂ (ppm)');axes[0].legend(fontsize=8)
            axes[1].step(annotated.timestamp,states.alarm.astype(int),where='post',label='Statistical alarm; not confirmed failure')
            axes[1].plot(annotated.timestamp,states.output_available.astype(int),label='Output available (simulation trust assumption)')
            axes[1].set_ylabel('Diagnostic state');axes[1].set_xlabel('Historical source-clock hour');axes[1].legend(fontsize=8)
            fig.suptitle(f'CONTROLLED VALIDATION SIMULATION · {run.manifest["dataset_id"]} · {family} · {fault}')
            _save(fig,image)
        if not html.exists(): export_html(animate_supervision(annotated,max_frames=36),html,standalone=False)
        for kind,path in [('csv',csv),('png',image),('html',html)]: run.register_artifact(f'co2_fault_{fault}_{kind}',path.relative_to(run.directory).as_posix())
        output[fault]={'event':injected.event,'evaluation':evaluate_fault_events(annotated.timestamp,injected.fault_mask,
            states.alarm,output_available=states.output_available,soft_sensor_available=states.estimate_available)}
    run.register_artifact('co2_fault_plotly_js','supervision/plotly.min.js')
    run.save_json('co2_supervision_results','supervision/results.json',{
        'simulation_only':True,'real_model_estimates':True,'faults':output,'configuration':asdict(config),
        'estimator_trust':'Explicit simulation assumption for finite nonnegative estimates and independently valid inputs; not deployment approval.',
        'no_confirmed_physical_faults':True,'health_alerts':'NOT_CONFIGURED'})


def notebook(summary):
    import nbformat
    import nbclient
    import nbconvert
    import asyncio
    from traitlets.config import Config
    if sys.platform=='win32': asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    folder=REPORT_ROOT/'notebooks';folder.mkdir(exist_ok=True)
    notebook=nbformat.v4.new_notebook()
    cells=[nbformat.v4.new_markdown_cell('# CO₂ soft-sensor study — Bolzano\n\nTwo separate configurations of the fifth SmartSoft pollutant. All models and results are real local artifacts; this notebook reloads results and never retrains by default.'),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport json, sys\nROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'configs/co2_benchmark.json').exists())\nsys.path.insert(0,str(ROOT/'smart-soft-saas-backend'))\nREPORT=ROOT/'datasets/reports/co2'\naudit=json.loads((REPORT/'dataset_audit.json').read_text(encoding='utf-8'))\nsummary=json.loads((REPORT/'experiment_summary.json').read_text(encoding='utf-8'))\nimport pandas as pd\nfrom IPython.display import display, Image\ndisplay(pd.DataFrame(audit['inventory'])[['year','rows','md5_verified','start','end']])"),
        nbformat.v4.new_markdown_cell('## Dataset and measurement provenance\n\n'+audit_description()),
        nbformat.v4.new_code_cell("display({k:audit[k] for k in ['selected_raw_rows','processed_rows','processed_missing','policy','limitations']})\ndisplay(Image(filename=str(REPORT/'figures/source_and_distribution.png')))\ndisplay(Image(filename=str(REPORT/'figures/correlation_and_missingness.png')))\ndisplay(Image(filename=str(REPORT/'figures/missing_heatmap.png')))"),
        nbformat.v4.new_markdown_cell('## Preprocessing, features and chronological splitting\n\nA uses four physical channels; B uses temperature and humidity only. Both exclude every CO₂-derived predictor. Shared causal lags (1/3/6 h), past-only rolling mean/std (3/6 h), differences and cyclic calendar features are reused. No filling crosses coverage gaps, rooms, DST ambiguity or partition boundaries. Feature and target scalers fit training only. Windows are 24 hours; horizon is zero.'),
        nbformat.v4.new_code_cell("for profile in ['co2','co2_esp32']:\n    metadata=json.loads((REPORT/f'{profile}_sequences.json').read_text(encoding='utf-8'))\n    display(profile, metadata['feature_names'], metadata['split'], metadata['partitions'])"),
        nbformat.v4.new_markdown_cell('## Four original architectures and training\n\nLinear Regression uses the original ordinary least-squares trainer. CNN uses Conv1D 32/64 channels and temporal pooling. MLP uses dense widths 64/32. LSTM uses the original recurrent 64/32 and dense 16 configuration. Input widths follow each saved schema. Neural models use Adam, standardized-target MSE and validation early stopping; every hyperparameter was fixed before training. Physical-unit metrics inverse-transform predictions. The original 16 pollutant artifacts are preserved.'),
        nbformat.v4.new_code_cell("display(json.loads((ROOT/'configs/co2_benchmark.json').read_text(encoding='utf-8'))['training'])\nresults=pd.read_csv(REPORT/'results.csv')\ndisplay(results)\nfor profile,data in summary['profiles'].items():\n    display(profile, data['selected_by_validation'], data['baselines'])"),
        nbformat.v4.new_markdown_cell('## Real model results and scientific figures\n\nBest models are selected by validation RMSE; their test outcomes remain untouched. Compare models only within one configuration and compare configurations on their common target timestamps. Persistence is a causal reference that requires previous measured CO₂; it is not an input to either deployable soft sensor.'),
        nbformat.v4.new_code_cell("from utils.persistence import ExperimentRun\nfor profile,data in summary['profiles'].items():\n    display(Image(filename=str(REPORT/f'figures/{profile}_comparison.png')))\n    for record in data['models']:\n        run=ExperimentRun(ROOT/record['artifact_path'])\n        for key in ['web_training_figure','web_test_regression']:\n            if key in run.manifest['artifact_paths']:\n                display(Image(filename=str(run.read_artifact(key))))\ndisplay(Image(filename=str(REPORT/'figures/profiles_comparison.png')))"),
        nbformat.v4.new_markdown_cell('## Sensor supervision\n\nSix controlled validation faults (spike, offset, drift, frozen, missing, disconnection) use real estimates and copied measurements. Residual references and thresholds use training only; illustrative CUSUM/duration settings are not validated failure limits. Statistical evidence means SUSPECT, not confirmed FAULT. Reconstructed output requires an explicitly trusted estimate and valid independent inputs. No health-concentration limits or real connected device is implied.'),
        nbformat.v4.new_code_cell("for profile,data in summary['profiles'].items():\n    display(profile, data['selected_by_validation']['model_id'])\n    for image in sorted((ROOT/data['selected_by_validation']['artifact_path']/'supervision').glob('*.png')):\n        display(Image(filename=str(image)))"),
        nbformat.v4.new_markdown_cell('## Reloaded inference demonstration\n\nThe following uses the saved schema, scaler, model and canonical raw hourly history without fitting or using CO₂ as input.'),
        nbformat.v4.new_code_cell("from model_bridge import create_predictor, replay_history, inference_context_rows\nfrom utils.data_loader import load_dataset\nfor profile,data in summary['profiles'].items():\n    selected=data['selected_by_validation'];run=ExperimentRun(ROOT/selected['artifact_path'])\n    proof=json.loads((REPORT/f\"{selected['model_id']}_{profile}.json\").read_text(encoding='utf-8'))\n    endpoint=pd.Timestamp(proof['historical_inference']['timestamp'])\n    raw=load_dataset(profile);history=raw[raw.timestamp.le(endpoint)].tail(run.manifest['window_size']+inference_context_rows(run.manifest))\n    display(replay_history(create_predictor(run),selected['model_id'],history,profile))"),
        nbformat.v4.new_markdown_cell('## Interpretation, hardware readiness and limitations\n\n'+summary['interpretation']+'\n\nOne room/year, uncertain clock timezone and calibration, averaged peaks, excluded coverage gaps and covariate shift limit transfer. A DHT11 feature schema does not establish its precision or CO₂ identifiability. ESP32/MQTT remain disconnected. No model is approved as a physical safety sensor. Reproduction commands and recorded errors are in the accompanying report.')]
    kernel_root=PROJECT_ROOT/'.cache/co2-jupyter'
    kernel_folder=kernel_root/'kernels/smartsoft-co2';kernel_folder.mkdir(parents=True,exist_ok=True)
    write_json(kernel_folder/'kernel.json',{'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
               'display_name':'SmartSoft CO2 (.venv)','language':'python','metadata':{'supported_encryption':['curve']}})
    os.environ['JUPYTER_PATH']=str(kernel_root)+os.pathsep+os.environ.get('JUPYTER_PATH','')
    for variable,directory in [('JUPYTER_RUNTIME_DIR','runtime'),('JUPYTER_CONFIG_DIR','config'),('IPYTHONDIR','ipython')]:
        location=kernel_root/directory;location.mkdir(exist_ok=True);os.environ[variable]=str(location)
    notebook.cells=cells;notebook.metadata={'kernelspec':{'name':'smartsoft-co2','display_name':'SmartSoft CO2 (.venv)','language':'python'}}
    path=folder/'CO2_Complete_Analysis.ipynb';nbformat.write(notebook,path)
    client=nbclient.NotebookClient(notebook,timeout=300,kernel_name='smartsoft-co2',resources={'metadata':{'path':str(PROJECT_ROOT)}},
                                 config=Config({'KernelManager':{'transport_encryption':'required'}}))
    client.execute();nbformat.write(notebook,path)
    html,_=nbconvert.HTMLExporter().from_notebook_node(notebook)
    (folder/'CO2_Complete_Analysis.html').write_text(html,encoding='utf-8')


def audit_description():
    return 'Pozza (2026), Zenodo DOI 10.5281/zenodo.20098783, CC BY 4.0 (MODERATE). Official checksums verified for all four CSVs. Manufacturer documentation identifies measured CO₂, not advertised eCO₂; exact sensor internals and traceable field calibration remain unverified. The 2024 file is aggregated to 8,784 end-labeled hourly bins with at least nine readings/channel; ambiguous clock observations are excluded. The raw files remain intact.'


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--notebook-only',action='store_true')
    options=parser.parse_args()
    if options.notebook_only:
        notebook(json.loads((REPORT_ROOT/'experiment_summary.json').read_text(encoding='utf-8')))
        print('CO2 NOTEBOOK EXECUTED AND EXPORTED',flush=True);return
    import torch
    torch.set_num_threads(1)
    profiles={};rows=[]
    for task in ('co2','co2_esp32'):
        records=[]
        prepared=prepare_dataset(task)
        for family in ('linear','mlp','cnn','lstm'):
            proof=json.loads((REPORT_ROOT/f'{family}_{task}.json').read_text(encoding='utf-8'))
            run=find_run(proof['run_id'])
            engine=create_predictor(run)
            supervision(run,prepared,engine,family,figures=False)
            example=proof['historical_inference']
            raw=__import__('utils.data_loader',fromlist=['load_dataset']).load_dataset(task)
            history=raw[raw.timestamp.le(pd.Timestamp(example['timestamp']))].tail(run.manifest['window_size']+inference_context_rows(run.manifest))
            timing=measure_execution(lambda:replay_history(engine,family,history,task),warmup=1,repeats=3,
                                     operation='raw_history_inference_including_saved_transforms')
            if 'co2_inference_timing' not in run.manifest['artifact_paths']: run.save_json('co2_inference_timing','co2_inference_timing.json',timing)
            metrics=json.loads(run.read_artifact('metrics').read_text())
            record={'model_id':family,'run_id':run.manifest['run_id'],'artifact_path':proof['artifact_path'],
                    'validation':metrics['validation'],'test':metrics['test'],'inference_ms':timing['average_call_latency_seconds']*1000}
            from verify_local_integration import training_seconds
            record['training_seconds']=training_seconds(run)
            records.append(record)
            for partition in ('validation','test'):
                rows.append({'configuration':task,'model':family,'partition':partition,**metrics[partition]['metrics'],
                    'unit':'ppm','training_seconds':record['training_seconds'],'inference_ms':record['inference_ms'],'artifact_path':proof['artifact_path']})
        best=min(records,key=lambda record:record['validation']['metrics']['rmse'])
        run=find_run(best['run_id']);engine=create_predictor(run)
        supervision(run,prepared,engine,best['model_id'],figures=True)
        baselines=json.loads(run.read_artifact('co2_baselines').read_text())
        profiles[task]={'models':records,'selected_by_validation':best,'baselines':baselines,
                        'raw_input_features':list(get_dataset_config(task).feature_columns),'feature_names':list(prepared.feature_names)}
        plt=_plt();fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        names=[r['model_id'] for r in records]
        for axis,partition in zip(axes,('validation','test')):
            axis.bar(names,[r[partition]['metrics']['rmse'] for r in records])
            axis.axhline(baselines['metrics'][partition]['training_target_mean']['metrics']['rmse'],ls='--',label='Training mean baseline')
            axis.axhline(baselines['metrics'][partition]['causal_measured_persistence']['metrics']['rmse'],ls=':',label='Measured persistence reference')
            axis.set_title(partition);axis.set_ylabel('RMSE (ppm)');axis.legend(fontsize=8)
        fig.suptitle(f'CO₂ / {task} · same evaluation sample identities per model');_save(fig,REPORT_ROOT/f'figures/{task}_comparison.png')
    summary={'generated_at':datetime.now(timezone.utc).isoformat(),'pollutant':'CO2','unit':'ppm','profiles':profiles,
        'interpretation':'Model choice is based solely on validation error. Final test scores, including poor/negative R², are reported without retuning. A/B are separate feature configurations; neither constitutes validated physical-sensor replacement or demonstrated DHT11 field accuracy.'}
    write_json(REPORT_ROOT/'experiment_summary.json',summary)
    pd.DataFrame(rows).to_csv(REPORT_ROOT/'results.csv',index=False)
    for partition in ('validation','test'):
        a=read_predictions(find_run(profiles['co2']['selected_by_validation']['run_id']))
        b=read_predictions(find_run(profiles['co2_esp32']['selected_by_validation']['run_id']))
        if not a.loc[a.partition.eq(partition),['timestamp','actual']].reset_index(drop=True).equals(b.loc[b.partition.eq(partition),['timestamp','actual']].reset_index(drop=True)):
            raise ValueError('A/B profiles do not share the exact evaluation timestamps and physical targets.')
    plt=_plt();fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    positions=np.arange(4)
    for j,(task,data) in enumerate(profiles.items()):
        ax.bar(positions+(j-.5)*.35,[r['test']['metrics']['rmse'] for r in data['models']],width=.35,label=task)
    ax.set_xticks(positions,('Linear','MLP','CNN','LSTM'));ax.set_ylabel('Test RMSE (ppm)');ax.set_title('Full-feature vs ESP32-compatible · same hourly target scope');ax.legend();_save(fig,REPORT_ROOT/'figures/profiles_comparison.png')
    notebook(summary)
    print('CO2 COMPARISONS, 12 CONTROLLED FAULT REPLAYS AND EXECUTED NOTEBOOK COMPLETE',flush=True)


if __name__=='__main__': main()
