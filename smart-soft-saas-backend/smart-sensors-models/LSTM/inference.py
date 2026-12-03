"""Trusted checkpoint inference with explicit ordered schemas and input health."""
import numpy as np
import pandas as pd
import torch
from config import HERE
from model import LSTMRegressor, ModelConfig
from utils.data_pipeline import load_preparation_artifacts
from utils.persistence import ExperimentRun
from utils.result_schema import validate_inference_compatibility

class LSTMPredictor:
    def __init__(self, run_directory, device='cpu'):
        self.run = ExperimentRun(run_directory)
        self.manifest = self.run.manifest
        if self.manifest['model_id'] != 'lstm':
            raise ValueError('Expected an LSTM experiment.')
        for key in self.manifest['artifact_paths']:
            if key.startswith('preprocessing_'):
                self.run.read_artifact(key)
        self.fitted = load_preparation_artifacts(self.run.directory / 'preprocessing')
        self.feature_names = tuple(self.fitted['feature_names'])
        self.window_size = self.fitted['config'].window_size
        if self.fitted['scaler'].method != self.manifest['scaling_configuration']['method']:
            raise ValueError('Scaler method disagrees with checkpoint manifest.')
        validate_inference_compatibility(self.manifest, dataset_id=self.fitted['dataset_id'], feature_names=self.feature_names, window_size=self.window_size)
        checkpoint = self.run.load_torch_checkpoint(map_location=device)
        architecture = checkpoint['architecture_configuration']
        if architecture != self.manifest['model_hyperparameters'] or architecture['input_size'] != len(self.feature_names):
            raise ValueError('Checkpoint architecture disagrees with manifest/schema.')
        self.device = torch.device(device)
        self.model = LSTMRegressor(ModelConfig(**architecture)).to(self.device)
        self.model.load_state_dict(checkpoint['state_dict']); self.model.eval()

    def predict_scaled(self, windows, *, feature_names):
        """For already standardized canonical windows; raw callers use predict_history."""
        x = np.array(windows, dtype=np.float32, copy=True)
        validate_inference_compatibility(self.manifest, dataset_id=self.fitted['dataset_id'], feature_names=feature_names,
            window_size=self.window_size, input_shape=x.shape)
        if x.ndim != 3 or not np.isfinite(x).all():
            raise ValueError('Expected finite (batch, window, features) values.')
        with torch.inference_mode():
            predicted = self.model(torch.from_numpy(x).to(self.device)).cpu().numpy()
        if self.fitted['config'].scale_target:
            predicted = self.fitted['scaler'].inverse_transform_target(predicted)
        return predicted

    def predict_history(self, observations):
        """Independent raw hourly history for exactly one device/station.

        Uses saved training-fitted objects. No target values are required and no
        target-based sequence filter is used at deployment.
        """
        dataset = self.fitted['preprocessor'].config
        frame = observations.copy(deep=True)
        required = [*dataset.feature_columns, 'timestamp'] + (['station'] if dataset.station_column else [])
        if not frame.columns.is_unique or set(required) - set(frame):
            raise ValueError('Missing required raw feature/metadata columns.')
        if [name for name in frame if name in dataset.feature_columns] != list(dataset.feature_columns):
            raise ValueError('Raw feature ordering disagrees with the saved task schema.')
        frame['timestamp'] = pd.to_datetime(frame.timestamp, errors='raise')
        if len(frame) < self.window_size or frame.timestamp.isna().any() or not frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
            raise ValueError('A continuous chronological hourly history is required.')
        if dataset.station_column and (frame.station.isna().any() or frame.station.nunique() != 1):
            raise ValueError('Exactly one station is required.')
        # Verify current independent sensors before bounded filling can mask an outage.
        endpoint = frame.iloc[-1][list(dataset.feature_columns)]
        from utils.supervision import check_input_health
        numeric = [name for name in dataset.feature_columns if name not in dataset.categorical_columns]
        healthy = bool(endpoint.notna().all() and not endpoint.isin(dataset.missing_value_markers).any()
            and check_input_health(endpoint[numeric].to_numpy(dtype=float))['inputs_available'])
        timestamp = frame.timestamp.iloc[-1]
        result = dict(model_id='lstm', dataset_id=dataset.dataset_id, timestamp=timestamp.isoformat(),
            station=frame.station.iloc[-1] if dataset.station_column else None, estimated_concentration=None,
            target_unit=dataset.target_unit, prediction_available=False, input_validation_status='UNAVAILABLE')
        if not healthy:
            return result
        # Remove any provided target so deployment predictions cannot depend on it.
        frame[dataset.target_column] = np.nan
        processor = self.fitted['preprocessor']
        processor.reset_history()
        processed = processor.transform(frame, carry_history=False)
        engineered = self.fitted['feature_engineer'].transform(processed)
        scaled = self.fitted['scaler'].transform_features(engineered.data)
        x = scaled[list(self.feature_names)].tail(self.window_size).to_numpy(dtype=np.float32)
        if not np.isfinite(x).all():
            return result
        prediction = self.predict_scaled(x[None], feature_names=self.feature_names)[0]
        result.update(estimated_concentration=float(prediction), prediction_available=True, input_validation_status='VALID')
        return result
