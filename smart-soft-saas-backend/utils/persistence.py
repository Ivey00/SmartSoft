"""Portable, collision-safe experiment artifacts. No model is trained here."""

from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import subprocess
from typing import Any
import uuid
import time

import joblib
import pandas as pd

from .config import PROJECT_ROOT, ASSET_ROOT, get_dataset_config
from .data_inspection import _json_safe
from .metrics import hardware_info
from .preprocessing_reports import _source_hashes
from .result_schema import SCHEMA_VERSION, MODEL_DIRECTORIES, RUN_STATUSES, safe_component, safe_artifact_path, validate_manifest, validate_predictions, validate_history

DEFAULT_RESULTS_ROOT = ASSET_ROOT / "smart-soft-saas-backend" / "smart-sensors-models"


def _task_source_hashes(dataset_id):
    if dataset_id == 'thermal':
        source=get_dataset_config(dataset_id).source_path
        return {str(source.relative_to(PROJECT_ROOT)):_hash(source)}
    if dataset_id in {'co2','co2_esp32'}:
        from .bolzano import source_hashes
        return source_hashes()
    return _source_hashes()


def _git_metadata() -> dict:
    def command(args):
        result=subprocess.run(["git",*args],cwd=PROJECT_ROOT,capture_output=True,text=True,check=False)
        return result.stdout.strip() if result.returncode==0 else None
    return {"commit":command(["rev-parse","HEAD"]),"dirty":bool(command(["status","--porcelain"]))}


def _hash(path: Path) -> str:
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


class ExperimentRun:
    def __init__(self, directory: Path | str):
        self.directory=Path(directory).resolve()
        self.manifest=validate_manifest(json.loads((self.directory/'manifest.json').read_text(encoding='utf-8')))
        for path in self.manifest['artifact_paths'].values(): safe_artifact_path(self.directory,path)

    def _manifest_write(self):
        validate_manifest(self.manifest)
        temporary=self.directory/f'.manifest-{uuid.uuid4().hex}.tmp'
        temporary.write_text(json.dumps(self.manifest,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
        # Windows scanners can briefly hold a newly written manifest. Keep the
        # atomic replacement contract and retry only transient access failures.
        for attempt in range(7):
            try:
                os.replace(temporary,self.directory/'manifest.json')
                break
            except PermissionError:
                if attempt == 6: raise
                time.sleep(min(.01*2**attempt,.2))

    def register_artifact(self, key: str, relative: str) -> Path:
        path=safe_artifact_path(self.directory,relative)
        if not path.is_file(): raise FileNotFoundError(path)
        if key in self.manifest['artifact_paths'] and self.manifest['artifact_paths'][key]!=relative:
            raise FileExistsError(f'Artifact key {key!r} already refers to another file.')
        self.manifest['artifact_paths'][key]=path.relative_to(self.directory).as_posix()
        self.manifest.setdefault('artifact_sha256',{})[key]=_hash(path)
        self._manifest_write()
        return path

    def _new_path(self, relative: str) -> Path:
        path=safe_artifact_path(self.directory,relative)
        if path.exists(): raise FileExistsError(f'Artifact already exists; never overwritten implicitly: {relative}')
        path.parent.mkdir(parents=True,exist_ok=True)
        return path

    def save_json(self, key: str, relative: str, data: Any) -> Path:
        normalized=_json_safe(data)
        encoded=json.dumps(normalized,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
        path=self._new_path(relative)
        with path.open('x',encoding='utf-8') as stream: stream.write(encoded)
        return self.register_artifact(key,relative)

    def save_predictions(self, data: pd.DataFrame) -> Path:
        validated=validate_predictions(data,self.manifest)
        path=self._new_path('predictions.csv')
        validated.to_csv(path,index=False,mode='x')
        return self.register_artifact('predictions','predictions.csv')

    def save_history(self, data: pd.DataFrame) -> Path:
        validated=validate_history(data)
        if validated.empty: raise ValueError('Do not create empty or fabricated training history.')
        path=self._new_path('history.csv'); validated.to_csv(path,index=False,mode='x')
        return self.register_artifact('history','history.csv')

    def save_metrics(self, metrics_by_partition: dict) -> Path:
        if not metrics_by_partition or set(metrics_by_partition)-{'train','validation','test'}:
            raise ValueError('Evaluation metrics must identify explicit available partitions.')
        for value in metrics_by_partition.values():
            if value.get('target_unit')!=self.manifest['target_unit'] or value.get('dataset_id')!=self.manifest['dataset_id']:
                raise ValueError('Metric dataset/physical unit disagrees with manifest.')
        return self.save_json('metrics','metrics.json',metrics_by_partition)

    def save_joblib(self, obj: Any, relative: str, *, key: str) -> Path:
        if not relative.endswith('.joblib'): raise ValueError('Use .joblib for trusted Python/scikit-learn artifacts.')
        path=self._new_path(relative)
        with path.open('xb') as stream: joblib.dump(obj,stream)
        return self.register_artifact(key,relative)

    def save_sklearn_model(self, model: Any, relative: str = 'checkpoints/model.joblib') -> Path:
        return self.save_joblib(model,relative,key='model_checkpoint')

    def save_torch_checkpoint(self, state_dict: dict, *, architecture_configuration: dict | None = None,
                              optimizer_state: dict | None = None, relative: str = 'checkpoints/model.pt') -> Path:
        import torch
        if not relative.endswith(('.pt','.pth')): raise ValueError('Use .pt/.pth for PyTorch state dictionaries.')
        if not isinstance(state_dict,dict) or not all(isinstance(name,str) and isinstance(value,torch.Tensor) for name,value in state_dict.items()):
            raise TypeError('Save a state dictionary of named tensors, never a serialized complete model object.')
        payload={'state_dict':state_dict}
        if architecture_configuration is not None: payload['architecture_configuration']=architecture_configuration
        if optimizer_state is not None: payload['optimizer_state']=optimizer_state
        path=self._new_path(relative)
        with path.open('xb') as stream: torch.save(payload,stream)
        return self.register_artifact('model_checkpoint',relative)

    def save_preparation(self, prepared: Any) -> None:
        if prepared.dataset_id!=self.manifest['dataset_id']: raise ValueError('Prepared dataset identity mismatch.')
        folder=safe_artifact_path(self.directory,'preprocessing')
        if folder.exists(): raise FileExistsError('Preprocessing artifacts already exist.')
        prepared.save_artifacts(folder)
        for path in folder.iterdir(): self.register_artifact(f'preprocessing_{path.stem}',path.relative_to(self.directory).as_posix())

    def read_artifact(self, key: str, *, verify_hash: bool = True) -> Path:
        if key not in self.manifest['artifact_paths']: raise FileNotFoundError(f'Artifact {key!r} is unavailable.')
        path=safe_artifact_path(self.directory,self.manifest['artifact_paths'][key])
        if not path.is_file(): raise FileNotFoundError(path)
        expected=self.manifest.get('artifact_sha256',{}).get(key)
        if verify_hash and expected and _hash(path)!=expected: raise ValueError('Artifact hash mismatch.')
        return path

    def load_joblib(self, key: str) -> Any:
        """Only load artifacts from a trusted source; joblib is pickle-based."""
        return joblib.load(self.read_artifact(key))

    def load_torch_checkpoint(self, *, map_location: str = 'cpu') -> dict:
        import torch
        return torch.load(self.read_artifact('model_checkpoint'),map_location=map_location,weights_only=True)

    def set_status(self, status: str, *, failure_reason: str | None = None):
        if status not in RUN_STATUSES: raise ValueError('Invalid run status.')
        if self.manifest['status'] in {'COMPLETED','FAILED'} and status!=self.manifest['status']:
            raise ValueError('Terminal runs cannot be reopened; create a new run.')
        self.manifest['status']=status
        if failure_reason is not None: self.manifest['failure_reason']=failure_reason
        self._manifest_write()

    def generate_report(self) -> Path:
        manifest=self.manifest
        lines=[f"# Experiment {manifest['run_id']}",'',
            '**SYNTHETIC DEMONSTRATION — no trained SmartSoft model**' if manifest['synthetic_demo'] else f"Model: {manifest['model_id']}; dataset: {manifest['dataset_id']}",'',
            f"Status: {manifest['status']}. Objective: {manifest['objective']}",'',
            f"Target: {manifest['target_name']} ({manifest['target_unit']}). Window: {manifest['window_size']}; horizon: {manifest['prediction_horizon']}.",'',
            '## Data preparation and configuration','', '```json',json.dumps({key:manifest[key] for key in ('feature_names','split_boundaries','preprocessing_configuration','feature_configuration','scaling_configuration','model_hyperparameters','training_configuration')},indent=2,ensure_ascii=False),'```','']
        if 'metrics' in manifest['artifact_paths']:
            metrics=json.loads(self.read_artifact('metrics').read_text(encoding='utf-8'))
            for partition,value in metrics.items():
                lines.extend([f'## {partition.upper()} metrics','',f"Coverage: {value.get('valid_pair_coverage')}; unit: {value.get('target_unit')}",'','```json',json.dumps(value,indent=2,ensure_ascii=False),'```',''])
        else: lines.extend(['Evaluation metrics not provided; no scores are invented.',''])
        lines.extend(['## Available artifacts',''])
        for key,relative in manifest['artifact_paths'].items(): lines.append(f'- [{key}]({relative})')
        lines.extend(['','## Assumptions and limitations','',
            'Validation and test results are separate. Missing artifacts are unavailable, not zero-valued results. Timing and supervision are included only when supplied as registered artifacts. Synthetic fixtures are never real benchmark performance. Only trusted joblib files may be loaded.','',
            '## Reproduction','', 'Use configs/shared_benchmark.json and the saved configuration/schema. See root README.md for Windows PowerShell commands.',''])
        path=self._new_path('report.md'); path.write_text('\n'.join(lines),encoding='utf-8')
        return self.register_artifact('report','report.md')


def create_experiment(model_id: str, dataset_id: str, *, root: Path | str | None = None,
                      prepared: Any = None, run_id: str | None = None, synthetic_demo: bool = False,
                      objective: str = 'Shared benchmark experiment', model_hyperparameters: dict | None = None,
                      training_configuration: dict | None = None) -> ExperimentRun:
    safe_component(model_id); safe_component(dataset_id)
    if prepared is not None and prepared.dataset_id!=dataset_id: raise ValueError('Prepared dataset identity disagrees with experiment identity.')
    if not synthetic_demo and model_id not in MODEL_DIRECTORIES: raise ValueError('Unsupported model identity.')
    if synthetic_demo and root is None: raise ValueError('Synthetic demonstrations require an explicit separate results root.')
    dataset=get_dataset_config(dataset_id) if not synthetic_demo else None
    identifier=safe_component(run_id or f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:12]}")
    base=DEFAULT_RESULTS_ROOT if root is None else Path(root)
    directory=base/(MODEL_DIRECTORIES.get(model_id,model_id))/'results'/dataset_id/identifier
    directory.mkdir(parents=True,exist_ok=False)
    meta=prepared.metadata if prepared is not None else {}
    names=list(prepared.feature_names) if prepared is not None else []
    manifest={
        'schema_version':SCHEMA_VERSION,'run_id':identifier,'model_id':model_id,'dataset_id':dataset_id,
        'created_at':datetime.now(timezone.utc).isoformat(),'status':'CREATED','random_seed':prepared.config.random_seed if prepared is not None else 42,
        'python_version':platform.python_version(),'dependency_versions':{dist.metadata['Name']:dist.version for dist in distributions() if dist.metadata['Name']},
        'hardware':{**hardware_info(),'device':(training_configuration or {}).get('device','not supplied')},'git':_git_metadata(),
        'raw_dataset_hashes':{} if synthetic_demo or meta.get('source_kind')=='provided_dataframe' else _task_source_hashes(dataset_id),
        'data_origin': 'synthetic_fixture' if synthetic_demo else meta.get('source_kind','source_inventory_only'),
        'feature_names':names,'target_name':prepared.target_column if prepared is not None else dataset.target_column if dataset else 'synthetic_target',
        'target_unit':prepared.target_unit if prepared is not None else dataset.target_unit if dataset else 'synthetic units',
        'sampling_frequency':prepared.config.sampling_frequency if prepared is not None else '1h',
        'window_size':prepared.config.window_size if prepared is not None else None,
        'prediction_horizon':prepared.config.prediction_horizon if prepared is not None else None,
        'split_boundaries':meta.get('split'),'preprocessing_configuration':meta.get('preprocessing_configuration'),
        'feature_configuration':meta.get('feature_configuration'),
        'scaling_configuration':{'method':prepared.scaler.method,'scale_target':prepared.config.scale_target} if prepared is not None else None,
        'model_hyperparameters':model_hyperparameters,'training_configuration':training_configuration,
        'artifact_paths':{},'artifact_sha256':{},'synthetic_demo':synthetic_demo,'objective':objective,
    }
    validate_manifest(manifest)
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    run=ExperimentRun(directory)
    run.save_json('configuration','config.json',{'preparation':meta,'model_hyperparameters':model_hyperparameters,'training_configuration':training_configuration})
    return run


def discover_runs(root: Path | str = DEFAULT_RESULTS_ROOT, *, include_synthetic: bool = False) -> list[dict]:
    base=Path(root).resolve()
    if not base.exists(): return []
    result=[]
    for path in sorted(base.glob('*/results/*/*/manifest.json')):
        if not path.resolve().is_relative_to(base): raise ValueError('Discovered manifest escapes results root.')
        run=ExperimentRun(path.parent)
        if run.manifest['synthetic_demo'] and not include_synthetic: continue
        result.append({'manifest':path.relative_to(base).as_posix(),'run_directory':path.parent.relative_to(base).as_posix(),
            'run_id':run.manifest['run_id'],'model_id':run.manifest['model_id'],'dataset_id':run.manifest['dataset_id'],
            'status':run.manifest['status'],'synthetic_demo':run.manifest['synthetic_demo'],'artifact_paths':run.manifest['artifact_paths']})
    return result


def list_available_datasets(root: Path | str = DEFAULT_RESULTS_ROOT) -> list[str]:
    return sorted({run['dataset_id'] for run in discover_runs(root)})


def read_predictions(run: ExperimentRun) -> pd.DataFrame:
    return validate_predictions(pd.read_csv(run.read_artifact('predictions'),parse_dates=['timestamp'],dtype={'sample_id':'string'}),run.manifest)


def read_history(run: ExperimentRun) -> pd.DataFrame:
    return validate_history(pd.read_csv(run.read_artifact('history')))


def export_experiment_index(root: Path | str, destination: Path | str, *, include_synthetic: bool = False) -> Path:
    path=Path(destination); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): raise FileExistsError('Experiment index already exists; choose a new explicit destination.')
    path.write_text(json.dumps({'schema_version':SCHEMA_VERSION,'runs':discover_runs(root,include_synthetic=include_synthetic)},indent=2)+'\n',encoding='utf-8')
    return path
