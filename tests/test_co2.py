"""CO2 provenance, temporal safety, feature isolation and saved-model integration."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utils.config import PROJECT_ROOT,CO2_TASKS,get_dataset_config,get_feature_config,get_benchmark_config
from utils.bolzano import PROCESSED_PATH,REPORT_ROOT,hourly_copy,raw_frame,raw_paths
from utils.data_loader import load_dataset
from utils.data_pipeline import prepare_dataset
from utils.result_schema import validate_manifest


def test_local_2024_is_the_official_unmodified_file():
    assert hashlib.md5(raw_paths()[2024].read_bytes()).hexdigest()=='0d82bc9ba02475934a19f522098f844c'
    audit=json.loads((REPORT_ROOT/'dataset_audit.json').read_text(encoding='utf-8'))
    assert audit['audit_completed_before_training'] and audit['processed_rows']<50000
    assert all(row['md5_verified'] for row in audit['inventory'])


def test_hourly_values_use_only_the_preceding_closed_interval():
    times=pd.date_range('2024-01-01 00:00',periods=24,freq='5min')
    f=pd.DataFrame({'timestamp':times,'Temperature':20.,'Humidity':50.,'CO2':np.r_[np.full(12,500.),np.full(12,1500.)],'Noise':40.,'Pressure':1000.})
    result,_=hourly_copy(f)
    assert result.timestamp.tolist()==[pd.Timestamp('2024-01-01 01:00'),pd.Timestamp('2024-01-01 02:00')]
    assert result.CO2.tolist()==[500.,1500.]
    f.loc[12:,'CO2']=9999.
    assert hourly_copy(f)[0].CO2.iloc[0]==500.


def test_ambiguous_clock_rows_are_not_merged_or_fold_invented():
    f=raw_frame(raw_paths()[2024])
    result,policy=hourly_copy(f)
    assert policy['clock_transition_rows_excluded']==22
    assert result.timestamp.is_unique
    assert result.loc[result.timestamp.eq(pd.Timestamp('2024-10-27T03:00')),'CO2'].isna().all()


@pytest.fixture(scope='module')
def prepared_profiles():
    return {task:prepare_dataset(task) for task in CO2_TASKS}


def test_esp32_inputs_and_histories_never_use_unavailable_channels_or_target(prepared_profiles):
    p=prepared_profiles['co2_esp32']
    assert get_dataset_config('co2_esp32').feature_columns==('Temperature','Humidity')
    assert not any('CO2' in name or 'Pressure' in name or 'Noise' in name or 'Occupancy' in name for name in p.feature_names)
    assert len(p.feature_names)==24
    assert get_benchmark_config('co2_esp32').forward_fill_limit==0


def test_both_profiles_share_exact_splits_timestamps_and_unscaled_targets(prepared_profiles):
    a,b=prepared_profiles['co2'],prepared_profiles['co2_esp32']
    assert a.metadata['split']['validation_start']==b.metadata['split']['validation_start']
    assert len(a.feature_names)==42
    for partition in ('train','validation','test'):
        x=a.partitions[partition].sequences;y=b.partitions[partition].sequences
        np.testing.assert_array_equal(x.target_timestamps,y.target_timestamps)
        np.testing.assert_array_equal(x.original_target_array[x.valid_target_indices],y.original_target_array[y.valid_target_indices])
        assert np.isfinite(x.feature_array[x.valid_start_indices[0]:x.valid_target_indices[0]+1]).all()


def test_scalers_fit_training_only_and_inverse_target_is_ppm(prepared_profiles):
    p=prepared_profiles['co2']
    training=p.train.engineered.data
    finite=training.CO2.dropna().to_numpy()
    np.testing.assert_allclose(p.scaler.target_scaler_.mean_,[finite.mean()],rtol=1e-12)
    transformed=p.scaler.transform_target(pd.DataFrame({'CO2':[500.,1000.]}))
    np.testing.assert_allclose(p.scaler.inverse_transform_target(transformed),[500.,1000.])
    assert p.train.engineered.data.timestamp.max()<p.validation.engineered.data.timestamp.min()
    assert p.validation.engineered.data.timestamp.max()<p.test.engineered.data.timestamp.min()


def test_feature_rolls_are_past_only_and_target_independent(prepared_profiles):
    from utils.feature_engineering import FeatureEngineer
    p=prepared_profiles['co2_esp32'];raw=p.train.preprocessing.data.head(30).copy()
    engineer=FeatureEngineer('co2_esp32');before=engineer.transform(raw)
    changed=raw.copy();changed.loc[20:,'Temperature']+=100;changed['CO2']=99999.
    after=engineer.transform(changed)
    np.testing.assert_allclose(before.features.iloc[:20],after.features.iloc[:20],equal_nan=True)
    assert before.data.Temperature_rolling_mean_3.iloc[20]==after.data.Temperature_rolling_mean_3.iloc[20]
    assert before.features.iloc[:6].isna().any(axis=1).all()


def test_original_artifact_manifests_remain_identical():
    baseline=json.loads((REPORT_ROOT/'existing_artifacts_before.json').read_text())
    for relative,value in baseline.items():
        assert hashlib.sha256((PROJECT_ROOT/relative).read_bytes()).hexdigest()==value['manifest_sha256']


def test_missing_co2_data_does_not_disable_original_tasks(monkeypatch):
    import web_api
    monkeypatch.setattr(web_api,'inventory',lambda:([],[]))
    def source(task):
        if task.startswith('co2'): raise FileNotFoundError('CO2 setup not run on this checkout.')
        c=get_dataset_config(task)
        return pd.DataFrame({'timestamp':pd.date_range('2024-01-01',periods=2,freq='h'),c.target_column:[1.,2.]})
    monkeypatch.setattr(web_api,'observations',source)
    catalog=web_api.catalog()
    assert {d['id'] for d in catalog['datasets']}=={'co','nox','so2','o3'}
    assert len(catalog['warnings'])==2


@pytest.mark.parametrize('task',['co2','co2_esp32'])
@pytest.mark.parametrize('family',['linear','mlp','cnn','lstm'])
def test_all_eight_saved_models_are_verified_and_schemas_reload(family,task):
    from utils.persistence import ExperimentRun,read_predictions
    from utils.data_pipeline import load_preparation_artifacts
    proof=json.loads((REPORT_ROOT/f'{family}_{task}.json').read_text())
    assert proof['status']=='VERIFIED' and proof['historical_inference']['same_pipeline_verified']
    run=ExperimentRun(PROJECT_ROOT/proof['artifact_path']);validate_manifest(run.manifest)
    fitted=load_preparation_artifacts(run.directory/'preprocessing')
    assert list(fitted['feature_names'])==run.manifest['feature_names']
    predictions=read_predictions(run)
    assert set(predictions.partition)=={'validation','test'}
    assert predictions.target_unit.eq('ppm').all()
    assert predictions.predicted.notna().all()
