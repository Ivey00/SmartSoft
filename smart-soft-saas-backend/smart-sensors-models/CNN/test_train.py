"""Focused tests for CNN training helpers using synthetic shared-format data."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

CNN_DIRECTORY = Path(__file__).resolve().parent
if str(CNN_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(CNN_DIRECTORY))

import train as cnn_train  # noqa: E402
from model import GasCNN  # noqa: E402
from utils.config import TimeSeriesConfig  # noqa: E402
from utils.model_adapters import adapt_for_model  # noqa: E402
from utils.time_series import IndexedSequenceDataset  # noqa: E402


FEATURE_NAMES = ("sensor_a", "sensor_b")
WINDOW_SIZE = 4


def make_adapter(*, row_count=11, partition="train"):
    """Construct a small real shared sequence adapter without reading source data."""
    dataset_id = "co"
    target_column = "CO(GT)"
    frame = pd.DataFrame({
        "sensor_a": np.linspace(0.0, 1.0, row_count, dtype=np.float32),
        "sensor_b": np.linspace(1.0, 2.0, row_count, dtype=np.float32),
        target_column: np.linspace(0.25, 0.75, row_count, dtype=np.float64),
        "timestamp": pd.date_range("2024-01-01", periods=row_count, freq="h"),
    })
    sequences = IndexedSequenceDataset(
        frame,
        FEATURE_NAMES,
        target_column,
        dataset_id=dataset_id,
        partition_name=partition,
        window_size=WINDOW_SIZE,
    )
    return adapt_for_model(sequences, "cnn")


class SyntheticPrepared:
    """Prepared-like object that fails if training inspects its test partition."""

    def __init__(self):
        self.dataset_id = "co"
        self.feature_names = FEATURE_NAMES
        self.config = TimeSeriesConfig(window_size=WINDOW_SIZE, random_seed=123)
        self.train = SimpleNamespace(sequences=make_adapter(partition="train").source)
        self.validation = SimpleNamespace(sequences=make_adapter(partition="validation").source)

    @property
    def test(self):
        raise AssertionError("The test partition must not be accessed during training.")


class FakeExperimentRun:
    """Capture the common persistence API without creating filesystem artifacts."""

    def __init__(self):
        self.directory = "synthetic-cnn-run"
        self.statuses = []
        self.history = None
        self.checkpoint = None
        self.architecture = None
        self.prepared = None
        self.summary = None

    def set_status(self, status, **kwargs):
        self.statuses.append((status, kwargs))

    def save_history(self, history):
        self.history = history.copy()

    def save_torch_checkpoint(self, state_dict, *, architecture_configuration=None, **kwargs):
        self.checkpoint = {name: value.detach().clone() for name, value in state_dict.items()}
        self.architecture = architecture_configuration

    def save_preparation(self, prepared):
        self.prepared = prepared

    def save_json(self, key, relative, data):
        assert key == "training_summary"
        assert relative == "training_summary.json"
        self.summary = data


def test_tensor_batch_converts_float32_and_checks_dimensions():
    # A transpose creates a non-contiguous input view like the CNN adapter's output.
    inputs = np.zeros((3, WINDOW_SIZE, len(FEATURE_NAMES)), dtype=np.float64).transpose(0, 2, 1)
    targets = np.arange(3, dtype=np.float64)
    tensors = cnn_train._tensor_batch(SimpleNamespace(inputs=inputs, targets=targets))

    assert tensors[0].shape == (3, len(FEATURE_NAMES), WINDOW_SIZE)
    assert tensors[1].shape == (3,)
    assert tensors[0].dtype == tensors[1].dtype == torch.float32
    assert tensors[0].is_contiguous()

    with pytest.raises(ValueError, match="shapes"):
        cnn_train._tensor_batch(SimpleNamespace(inputs=np.zeros((3, 8)), targets=targets))
    with pytest.raises(ValueError, match="shapes"):
        cnn_train._tensor_batch(SimpleNamespace(inputs=np.zeros((3, 2, 4)), targets=np.zeros((3, 1))))
    with pytest.raises(ValueError, match="shapes"):
        cnn_train._tensor_batch(SimpleNamespace(inputs=np.zeros((3, 2, 4)), targets=np.zeros(2)))


def test_train_epoch_updates_weights_and_consumes_get_batch_batches():
    adapter = make_adapter()

    class RecordingAdapter:
        def __init__(self, source):
            self.source = source
            self.batch_sizes = []

        def __len__(self):
            return len(self.source)

        def get_batch(self, indices):
            batch = self.source.get_batch(indices)
            self.batch_sizes.append(len(batch.targets))
            return batch

    recorded = RecordingAdapter(adapter)
    model = GasCNN(n_features=2, window_size=WINDOW_SIZE)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    generator = torch.Generator(device="cpu").manual_seed(7)

    loss = cnn_train.train_epoch(model, recorded, optimizer, nn.MSELoss(), batch_size=3, generator=generator)

    assert np.isfinite(loss)
    assert recorded.batch_sizes == [3, 3, 2]
    assert any(not torch.equal(before[name], value) for name, value in model.state_dict().items())


def test_validate_epoch_computes_loss_without_changing_weights():
    adapter = make_adapter(partition="validation")
    model = GasCNN(n_features=2, window_size=WINDOW_SIZE)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}

    loss = cnn_train.validate_epoch(model, adapter, nn.MSELoss(), batch_size=3)

    assert np.isfinite(loss)
    assert not model.training
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_training_selects_best_validation_checkpoint_stops_early_and_ignores_test(monkeypatch):
    prepared = SyntheticPrepared()
    run = FakeExperimentRun()
    validation_losses = iter((0.4, 0.2, 0.3, 0.35))
    trained_epochs = []

    monkeypatch.setattr(cnn_train, "create_experiment", lambda *args, **kwargs: run)

    def train_one_epoch(model, adapter, optimizer, loss_fn, batch_size, generator):
        trained_epochs.append(len(trained_epochs) + 1)
        with torch.no_grad():
            model.output.bias.fill_(trained_epochs[-1])
        return 0.5

    monkeypatch.setattr(cnn_train, "train_epoch", train_one_epoch)
    monkeypatch.setattr(cnn_train, "validate_epoch", lambda *args, **kwargs: next(validation_losses))

    result = cnn_train.train_prepared_model(prepared, epochs=10, batch_size=4, patience=2)

    assert result is run
    assert trained_epochs == [1, 2, 3, 4]
    assert run.summary["best_epoch"] == 2
    assert run.summary["best_validation_loss"] == pytest.approx(0.2)
    assert run.summary["early_stopping_epoch"] == 4
    assert run.summary["epochs_completed"] == 4
    assert run.history["is_best_epoch"].tolist() == [False, True, False, False]
    assert run.checkpoint["output.bias"].item() == pytest.approx(2.0)
    assert run.architecture == {
        "n_features": 2,
        "window_size": WINDOW_SIZE,
        "conv_channels": (32, 64),
    }
    assert run.prepared is prepared
    assert [status for status, _ in run.statuses] == ["RUNNING", "COMPLETED"]


def test_train_epoch_rejects_nonfinite_loss_and_invalid_data():
    adapter = make_adapter()
    model = GasCNN(n_features=2, window_size=WINDOW_SIZE)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    generator = torch.Generator(device="cpu").manual_seed(1)

    def infinite_loss(predictions, targets):
        return predictions.new_tensor(float("inf"))

    with pytest.raises(FloatingPointError, match="training loss"):
        cnn_train.train_epoch(model, adapter, optimizer, infinite_loss, batch_size=2, generator=generator)

    class NonFiniteAdapter:
        def __len__(self):
            return 1

        def get_batch(self, indices):
            batch = adapter.get_batch(np.array([0]))
            inputs = batch.inputs.copy()
            inputs[0, 0, 0] = np.nan
            return replace(batch, inputs=inputs)

    with pytest.raises(FloatingPointError, match="training loss"):
        cnn_train.train_epoch(
            model,
            NonFiniteAdapter(),
            optimizer,
            nn.MSELoss(),
            batch_size=1,
            generator=torch.Generator(device="cpu").manual_seed(1),
        )


def test_validate_epoch_rejects_nonfinite_loss():
    adapter = make_adapter(partition="validation")
    model = GasCNN(n_features=2, window_size=WINDOW_SIZE)

    def infinite_loss(predictions, targets):
        return predictions.new_tensor(float("inf"))

    with pytest.raises(FloatingPointError, match="validation loss"):
        cnn_train.validate_epoch(model, adapter, infinite_loss, batch_size=3)
