"""Shape and forward-pass checks using synthetic shared-contract sequences."""

from pathlib import Path
from io import BytesIO
import sys

import numpy as np
import pandas as pd
import pytest
import torch

CNN_DIRECTORY = Path(__file__).resolve().parent
if str(CNN_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(CNN_DIRECTORY))

from model import GasCNN  # noqa: E402
from utils.config import get_dataset_config
from utils.feature_engineering import FeatureEngineer
from utils.model_adapters import adapt_for_model
from utils.time_series import IndexedSequenceDataset


TASK_FEATURE_COUNTS = {"co": 14, "nox": 14, "so2": 18, "o3": 18}
WINDOW_SIZE = 24


def synthetic_cnn_adapter(dataset_id: str):
    """Build windows from the configured feature schema, without reading CSVs."""
    dataset = get_dataset_config(dataset_id)
    feature_names = FeatureEngineer(dataset_id).get_feature_names()
    assert len(feature_names) == TASK_FEATURE_COUNTS[dataset_id]

    row_count = WINDOW_SIZE + 6
    frame = pd.DataFrame(
        np.arange(row_count * len(feature_names), dtype=np.float32).reshape(row_count, -1),
        columns=feature_names,
    )
    frame[dataset.target_column] = np.linspace(1.0, 2.0, row_count)
    frame[dataset.timestamp_column] = pd.date_range("2024-01-01", periods=row_count, freq="h")
    if dataset.station_column:
        frame[dataset.station_column] = "synthetic-station"

    sequences = IndexedSequenceDataset(
        frame,
        feature_names,
        dataset.target_column,
        dataset_id=dataset_id,
        partition_name="train",
        window_size=WINDOW_SIZE,
    )
    return adapt_for_model(sequences, "cnn")


@pytest.mark.parametrize("dataset_id", ["co", "nox", "so2", "o3"])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_shared_cnn_shapes_and_cpu_forward(dataset_id: str, batch_size: int) -> None:
    adapter = synthetic_cnn_adapter(dataset_id)
    feature_count = TASK_FEATURE_COUNTS[dataset_id]
    assert adapter.shape[1:] == (feature_count, WINDOW_SIZE)
    assert len(adapter) >= batch_size

    batch = adapter.get_batch(np.arange(batch_size))
    assert batch.inputs.shape == (batch_size, feature_count, WINDOW_SIZE)
    assert batch.inputs.dtype == np.float32

    model = GasCNN(n_features=feature_count, window_size=WINDOW_SIZE).cpu().eval()
    with torch.inference_mode():
        predictions = model(torch.from_numpy(np.ascontiguousarray(batch.inputs)))

    assert predictions.device.type == "cpu"
    assert predictions.shape == (batch_size,)
    assert torch.isfinite(predictions).all()


def test_rejects_invalid_input_rank_and_dimensions() -> None:
    model = GasCNN(n_features=14, window_size=WINDOW_SIZE)

    with pytest.raises(ValueError, match="2-dimensional"):
        model(torch.zeros(2, 14 * WINDOW_SIZE))
    with pytest.raises(ValueError, match="Expected inputs with shape"):
        model(torch.zeros(2, WINDOW_SIZE, 14))
    with pytest.raises(ValueError, match="at least one sample"):
        model(torch.zeros(0, 14, WINDOW_SIZE))
    with pytest.raises(TypeError, match="floating-point"):
        model(torch.zeros(2, 14, WINDOW_SIZE, dtype=torch.int64))
    with pytest.raises(TypeError, match="torch.Tensor"):
        model(np.zeros((2, 14, WINDOW_SIZE), dtype=np.float32))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_features": 0, "window_size": WINDOW_SIZE},
        {"n_features": 14, "window_size": 1},
        {"n_features": 14, "window_size": WINDOW_SIZE, "conv_channels": (32,)},
    ],
)
def test_rejects_invalid_model_configuration(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        GasCNN(**kwargs)


def test_state_dict_round_trip_preserves_predictions() -> None:
    model = GasCNN(n_features=18, window_size=WINDOW_SIZE).eval()
    restored = GasCNN(n_features=18, window_size=WINDOW_SIZE).eval()
    checkpoint = BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    inputs = torch.randn(2, 18, WINDOW_SIZE)

    with torch.inference_mode():
        torch.testing.assert_close(model(inputs), restored(inputs))
