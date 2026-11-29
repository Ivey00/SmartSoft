import numpy as np
import pytest

from utils.model_adapters import adapt_for_model
from utils.time_series import IndexedSequenceDataset


@pytest.mark.parametrize("model,shape", [("lstm", (3, 2)), ("cnn", (2, 3)), ("mlp", (6,)), ("linear", (6,))])
def test_shapes_identity_and_flatten_order(make_frame, model, shape):
    seq = IndexedSequenceDataset(make_frame(n=12), ["T", "RH"], "CO(GT)", dataset_id="co", window_size=3)
    adapter = adapt_for_model(seq, model)
    assert adapter[0].inputs.shape == shape
    assert adapter[0].target == seq[0].target
    assert adapter[0].endpoint_timestamp == seq[0].endpoint_timestamp
    batch = adapter.materialize()
    np.testing.assert_array_equal(batch.targets, seq.materialize().targets)
    np.testing.assert_array_equal(batch.stations, seq.stations)
    if model in {"mlp", "linear"}:
        np.testing.assert_array_equal(adapter[0].inputs, seq[0].inputs.reshape(-1))
    assert sum(len(batch.targets) for batch in adapter.iter_batches(4)) == len(seq)


def test_empty_adapter_shape(make_frame):
    seq = IndexedSequenceDataset(make_frame(n=2), ["T"], "CO(GT)", dataset_id="co", window_size=3)
    assert adapt_for_model(seq, "mlp").materialize().inputs.shape == (0, 3)
