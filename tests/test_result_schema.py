import numpy as np
import pandas as pd
import pytest
from utils.demo_data import synthetic_predictions, synthetic_history
from utils.result_schema import safe_artifact_path, validate_predictions, validate_history, validate_inference_compatibility
from utils.persistence import create_experiment


@pytest.mark.parametrize('relative',['../secret.json','a/../../secret.json','C:/secret.json','/absolute.json','a\\..\\secret.json','CON.json'])
def test_artifact_path_traversal_is_rejected(tmp_path,relative):
    with pytest.raises(ValueError): safe_artifact_path(tmp_path,relative)


def test_prediction_residual_alignment_and_history_validation():
    data=synthetic_predictions(n=8)
    assert validate_predictions(data).prediction_available.all()
    data.loc[0,'residual']=999
    with pytest.raises(ValueError,match='Residual'): validate_predictions(data)
    history=synthetic_history()
    assert len(validate_history(history))==12
    with pytest.raises(ValueError): validate_history(history.iloc[::-1])


def test_manifest_compatibility_checks(tmp_path):
    run=create_experiment('lstm','co',root=tmp_path)
    run.manifest['feature_names']=['x','y']; run.manifest['window_size']=24; run.manifest['prediction_horizon']=0
    validate_inference_compatibility(run.manifest,dataset_id='co',feature_names=['x','y'],window_size=24,input_shape=(8,24,2))
    with pytest.raises(ValueError): validate_inference_compatibility(run.manifest,dataset_id='co',feature_names=['y','x'],window_size=24)
    with pytest.raises(ValueError): validate_inference_compatibility(run.manifest,dataset_id='co',feature_names=['x','y'],window_size=12)
    with pytest.raises(ValueError): validate_inference_compatibility(run.manifest,dataset_id='co',feature_names=['x','y'],window_size=24,input_shape=(8,2,24))
