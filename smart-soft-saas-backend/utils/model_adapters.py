"""Shape-only views over one canonical supervised sample list; no filtering."""

from dataclasses import replace
from typing import Any, Iterator

import numpy as np

from .time_series import DEFAULT_MATERIALIZATION_LIMIT, IndexedSequenceDataset, SequenceBatch, SequenceSample


class ModelInputAdapter:
    def __init__(self, source: IndexedSequenceDataset, model_type: str) -> None:
        if model_type not in {"lstm", "cnn", "mlp", "linear"}:
            raise ValueError("model_type must be lstm, cnn, mlp, or linear.")
        self.source, self.model_type = source, model_type

    def __len__(self) -> int:
        return len(self.source)

    @property
    def shape(self) -> tuple[int, ...]:
        n, window, features = self.source.shape
        return (n, window, features) if self.model_type == "lstm" else (n, features, window) if self.model_type == "cnn" else (n, window * features)

    def _inputs(self, values: np.ndarray, *, batch: bool) -> np.ndarray:
        if self.model_type == "lstm":
            return values
        if self.model_type == "cnn":
            return values.transpose(0, 2, 1) if batch else values.T
        # C-order flatten: oldest time first, canonical feature order within each time.
        return values.reshape(len(values), self.source.window_size * len(self.source.feature_names)) if batch else values.reshape(-1)

    def __getitem__(self, index: int) -> SequenceSample:
        sample = self.source[index]
        return replace(sample, inputs=self._inputs(sample.inputs, batch=False))

    def get_batch(self, indices: Any, *, max_bytes: int | None = DEFAULT_MATERIALIZATION_LIMIT) -> SequenceBatch:
        batch = self.source.get_batch(indices, max_bytes=max_bytes)
        return replace(batch, inputs=self._inputs(batch.inputs, batch=True))

    def iter_batches(self, batch_size: int = 1024) -> Iterator[SequenceBatch]:
        for batch in self.source.iter_batches(batch_size):
            yield replace(batch, inputs=self._inputs(batch.inputs, batch=True))

    def materialize(self, *, max_bytes: int | None = DEFAULT_MATERIALIZATION_LIMIT) -> SequenceBatch:
        batch = self.source.materialize(max_bytes=max_bytes)
        return replace(batch, inputs=self._inputs(batch.inputs, batch=True))


def adapt_for_model(partition: Any, model_type: str) -> ModelInputAdapter:
    source = partition if isinstance(partition, IndexedSequenceDataset) else getattr(partition, "sequences", None)
    if not isinstance(source, IndexedSequenceDataset):
        raise TypeError("Provide an IndexedSequenceDataset or prepared partition with .sequences.")
    return ModelInputAdapter(source, model_type)
