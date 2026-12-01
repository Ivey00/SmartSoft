import numpy as np
import pandas as pd
import pytest

from utils.time_series import IndexedSequenceDataset


def make_sequences(data, **kwargs):
    return IndexedSequenceDataset(data, ["T", "RH"], "CO(GT)", dataset_id="co", **kwargs)


def test_alignment_stride_lazy_views_and_batches(make_frame):
    data = make_frame(n=12)
    sequences = make_sequences(data, window_size=3, stride=2)
    assert len(sequences) == 5
    assert sequences.valid_start_indices.tolist() == [0, 2, 4, 6, 8]
    sample = sequences[0]
    np.testing.assert_allclose(sample.inputs, data[["T", "RH"]].iloc[:3])
    assert sample.target == data["CO(GT)"].iloc[2]
    assert sample.endpoint_timestamp == data.timestamp.iloc[2].to_datetime64()
    assert np.shares_memory(sample.inputs, sequences.feature_array)
    assert not sample.inputs.flags.writeable
    batches = list(sequences.iter_batches(2))
    assert [len(batch.targets) for batch in batches] == [2, 2, 1]
    np.testing.assert_allclose(sequences.materialize().inputs, np.concatenate([batch.inputs for batch in batches]))
    with pytest.raises(MemoryError):
        sequences.materialize(max_bytes=1)
    assert sequences.feature_array.dtype == np.float32


def test_missing_context_labels_accepted_but_endpoint_and_inputs_rejected(make_frame):
    data = make_frame(n=8)
    data.loc[0:1, "CO(GT)"] = np.nan
    seq = make_sequences(data, window_size=3)
    assert seq.valid_start_indices[0] == 0
    data.loc[3, "CO(GT)"] = np.nan
    data.loc[4, "T"] = np.nan
    seq = make_sequences(data, window_size=3)
    assert 3 not in seq.valid_end_indices
    assert not set(seq.valid_end_indices) & {4, 5, 6}
    assert sum(seq.rejection_counts.values()) + len(seq) == seq.candidate_count
    assert sum(seq.overlapping_diagnostic_counts.values()) >= sum(seq.rejection_counts.values())


def test_gaps_partitions_and_target_leakage(make_frame):
    data = make_frame(n=8)
    data.loc[4:, "timestamp"] += pd.Timedelta(hours=1)
    seq = make_sequences(data, window_size=3)
    assert not set(seq.valid_end_indices) & {4, 5}
    with pytest.raises(ValueError, match="Targets"):
        IndexedSequenceDataset(data, ["CO(GT)"], "CO(GT)", dataset_id="co")
    data["partition"] = ["train"] * 4 + ["test"] * 4
    with pytest.raises(ValueError, match="one matching partition"):
        make_sequences(data, window_size=3)


def test_station_isolation_global_endpoint_order_and_horizon(make_frame):
    data = pd.concat([make_frame("so2", n=6, station="B"), make_frame("so2", n=6, station="A")], ignore_index=True)
    seq = IndexedSequenceDataset(data, ["TEMP"], "SO2", dataset_id="so2", window_size=3, prediction_horizon=1)
    assert len(seq) == 6
    assert seq.stations.tolist()[:2] == ["A", "B"]
    assert (np.diff(seq.endpoint_timestamps) >= np.timedelta64(0, "h")).all()
    assert (seq.target_timestamps - seq.endpoint_timestamps == np.timedelta64(1, "h")).all()
    for sample in (seq[i] for i in range(len(seq))):
        assert len(set(seq.station_codes[sample.start_index:sample.target_index + 1])) == 1


def test_float32_overflow_and_empty_dataset(make_frame):
    data = make_frame()
    data.loc[0, "T"] = 1e300
    with pytest.raises(ValueError, match="float32"):
        make_sequences(data)
    seq = make_sequences(data.iloc[:0], window_size=3)
    assert seq.materialize().inputs.shape == (0, 3, 2)


def test_torch_map_protocol(make_frame):
    import importlib.util
    seq = make_sequences(make_frame(n=8), window_size=3)
    if importlib.util.find_spec("torch") is None:
        with pytest.raises(ImportError, match="requires torch"):
            seq.as_torch()
    else:
        import torch
        batch = next(iter(torch.utils.data.DataLoader(seq.as_torch(), batch_size=2)))
        assert tuple(batch["inputs"].shape) == (2, 3, 2)
