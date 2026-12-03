"""Check model and shared adapter compatibility on the four benchmark tasks."""

import pytest
import torch

from model import GasMLP
from utils.data_pipeline import prepare_dataset
from utils.model_adapters import adapt_for_model


@pytest.mark.smoke
@pytest.mark.parametrize("dataset_id, expected_width", [("co", 336), ("nox", 336), ("so2", 432), ("o3", 432)])
def test_benchmark_input_and_output_shapes(dataset_id: str, expected_width: int) -> None:
    prepared = prepare_dataset(dataset_id)
    inputs = adapt_for_model(prepared.train, "mlp")
    model = GasMLP(input_dim=inputs.shape[1]).eval()

    for batch_size in (1, 4):
        batch = next(inputs.iter_batches(batch_size))
        assert batch.inputs.shape == (batch_size, expected_width)
        with torch.inference_mode():
            predictions = model(torch.from_numpy(batch.inputs))

        assert predictions.shape == batch.targets.shape == (batch_size,)
        assert torch.isfinite(predictions).all()


@pytest.mark.parametrize("width, hidden", [(336, (96, 48)), (432, (64, 32))])
def test_backward_produces_finite_gradients(width, hidden):
    generator = torch.Generator().manual_seed(42)
    model = GasMLP(width, hidden)
    inputs = torch.randn(4, width, generator=generator)
    targets = torch.ones(4)
    torch.nn.MSELoss()(model(inputs), targets).backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
