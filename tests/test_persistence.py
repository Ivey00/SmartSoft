import json
import numpy as np
import pandas as pd
import pytest
from utils.persistence import create_experiment, ExperimentRun, discover_runs, export_experiment_index, read_predictions, read_history
from utils.demo_data import synthetic_predictions, synthetic_history
from utils.metrics import evaluate_regression
from utils.data_pipeline import prepare_dataset, load_preparation_artifacts


def test_unique_runs_collision_prevention_and_discovery(tmp_path):
    a=create_experiment('lstm','co',root=tmp_path)
    b=create_experiment('lstm','co',root=tmp_path)
    assert a.manifest['run_id']!=b.manifest['run_id']
    with pytest.raises(FileExistsError): create_experiment('lstm','co',root=tmp_path,run_id=a.manifest['run_id'])
    assert len(discover_runs(tmp_path))==2
    path=export_experiment_index(tmp_path,tmp_path/'index.json')
    assert len(json.loads(path.read_text())['runs'])==2
    with pytest.raises(FileExistsError): export_experiment_index(tmp_path,path)


def test_synthetic_predictions_metrics_history_and_report(tmp_path):
    run=create_experiment('SYNTHETIC-estimator-A','SYNTHETIC-co',root=tmp_path,synthetic_demo=True)
    data=synthetic_predictions(n=12)
    run.save_predictions(data); run.save_history(synthetic_history())
    result=evaluate_regression(data.actual,data.predicted,target_unit='synthetic units',dataset_id='SYNTHETIC-co',sample_ids=data.sample_id)
    run.save_metrics({'validation':result})
    run.set_status('RUNNING'); run.set_status('COMPLETED')
    assert len(read_predictions(run))==12 and len(read_history(run))==12
    report=run.generate_report().read_text(encoding='utf-8')
    assert 'SYNTHETIC' in report and 'VALIDATION metrics' in report
    assert not list(run.directory.rglob('*.pt'))
    assert discover_runs(tmp_path)==[] and len(discover_runs(tmp_path,include_synthetic=True))==1
    with pytest.raises(FileExistsError): run.save_predictions(data)
    with pytest.raises(FileNotFoundError): run.read_artifact('nonexistent')


def test_preparation_and_trusted_joblib_roundtrip(make_frame,tmp_path):
    prepared=prepare_dataset('co',dataframe=make_frame(n=100),window_size=6)
    run=create_experiment('mlp','co',root=tmp_path,prepared=prepared)
    run.save_preparation(prepared)
    loaded=load_preparation_artifacts(run.directory/'preprocessing')
    assert loaded['scaler'].feature_names_==list(prepared.feature_names)
    run.save_joblib({'fixture':'not a trained model'},'fixtures/object.joblib',key='fixture')
    assert run.load_joblib('fixture')['fixture']=='not a trained model'


def test_pytorch_state_dictionary_safe_roundtrip(tmp_path):
    import torch
    run=create_experiment('lstm','co',root=tmp_path)
    # Tensor fixture only: no architecture or model is constructed/trained.
    run.save_torch_checkpoint({'fixture_tensor':torch.arange(4)},architecture_configuration={'fixture_only':True})
    loaded=run.load_torch_checkpoint()
    assert torch.equal(loaded['state_dict']['fixture_tensor'],torch.arange(4))
    assert loaded['architecture_configuration']['fixture_only']


def test_tampered_manifest_path_is_rejected(tmp_path):
    run=create_experiment('lstm','co',root=tmp_path)
    manifest=run.manifest.copy(); manifest['artifact_paths']={'bad':'../../outside.json'}
    (run.directory/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError): ExperimentRun(run.directory)
