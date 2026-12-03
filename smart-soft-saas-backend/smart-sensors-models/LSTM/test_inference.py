"""Inference integration against small shared preparation fixtures."""
from dataclasses import asdict
import numpy as np
import pandas as pd
import pytest
import torch
from config import benchmark, TrainingConfig, setup
from model import LSTMRegressor, ModelConfig
from inference import LSTMPredictor
from utils.config import get_dataset_config
from utils.data_pipeline import prepare_dataset
from utils.persistence import create_experiment

@pytest.fixture(params=['co','nox','so2','o3'])
def fixture_run(request,tmp_path):
    setup(TrainingConfig())
    task = request.param; dataset = get_dataset_config(task)
    n = 500
    frame = pd.DataFrame({name:np.linspace(1,3,n) for name in dataset.feature_columns if name!='wd'})
    frame['timestamp'] = pd.date_range('2020-01-01',periods=n,freq='h')
    frame[dataset.target_column] = np.linspace(1,2,n)
    if dataset.station_column: frame['station']='A'; frame['wd']='N'
    frame = frame[[*dataset.feature_columns,'timestamp',dataset.target_column] + (['station'] if dataset.station_column else [])]
    prepared = prepare_dataset(task,config=benchmark(),dataframe=frame)
    model = LSTMRegressor(ModelConfig(len(prepared.feature_names)))
    run = create_experiment('lstm',task,root=tmp_path,run_id='t',prepared=prepared,model_hyperparameters=model.configuration())
    run.save_preparation(prepared); run.save_torch_checkpoint(model.state_dict(),architecture_configuration=model.configuration())
    return run,prepared,frame

def test_predict_restore_alignment(fixture_run):
    run,prepared,frame = fixture_run
    predictor = LSTMPredictor(run.directory)
    sample = prepared.validation.sequences[0]
    x = sample.inputs[None]
    first = predictor.predict_scaled(x,feature_names=prepared.feature_names)
    assert first.shape == (1,)
    assert np.array_equal(first,LSTMPredictor(run.directory).predict_scaled(x,feature_names=prepared.feature_names))
    response = predictor.predict_history(frame.tail(24))
    assert response['prediction_available'] and response['timestamp']==frame.timestamp.iloc[-1].isoformat()
    assert response['target_unit']==prepared.target_unit
    with pytest.raises(ValueError): predictor.predict_scaled(x,feature_names=prepared.feature_names[::-1])
    with pytest.raises(ValueError): predictor.predict_scaled(x[:,:-1],feature_names=prepared.feature_names)
    with pytest.raises(ValueError): predictor.predict_history(frame.drop(columns=prepared.preprocessor.config.feature_columns[0]))
    missing = frame.tail(24).copy(); missing.iloc[-1,missing.columns.get_loc(prepared.preprocessor.config.feature_columns[0])]=np.nan
    assert not predictor.predict_history(missing)['prediction_available']

def test_near_zero_residual_survives_csv_roundtrip(fixture_run,tmp_path):
    """Short float32 CSV formatting must not corrupt nearly perfect residuals."""
    from types import SimpleNamespace
    from evaluate import predictions
    from utils.result_schema import validate_predictions
    run,prepared,_ = fixture_run
    predicted = np.float32(100.1)
    prepared.validation.sequences.original_target_array = np.full_like(
        prepared.validation.sequences.original_target_array,float(predicted)+1e-9)
    predictor = SimpleNamespace(manifest=run.manifest,feature_names=prepared.feature_names,
        predict_scaled=lambda x,**kwargs:np.full(len(x),predicted,dtype=np.float32))
    frame = predictions(predictor,prepared.validation)
    path=tmp_path/'predictions.csv'
    frame.to_csv(path,index=False)
    restored=validate_predictions(pd.read_csv(path,parse_dates=['timestamp']),run.manifest)
    np.testing.assert_allclose(restored.residual,1e-9,atol=1e-12)
