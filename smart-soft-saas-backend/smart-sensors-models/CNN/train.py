"""Train 1D CNN gas regressors on the shared chronological benchmark."""

import argparse
from copy import deepcopy
import json
import math
import random
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from model import GasCNN
from utils.config import PROJECT_ROOT, TimeSeriesConfig
from utils.data_pipeline import prepare_dataset
from utils.model_adapters import adapt_for_model
from utils.persistence import create_experiment


def _tensor_batch(batch):
    """Convert one shared NumPy batch to contiguous float32 torch tensors."""
    inputs_array = np.ascontiguousarray(batch.inputs, dtype=np.float32)
    targets_array = np.ascontiguousarray(batch.targets, dtype=np.float32)
    inputs = torch.from_numpy(inputs_array)
    targets = torch.from_numpy(targets_array)
    if inputs.ndim != 3 or targets.ndim != 1 or inputs.shape[0] != targets.shape[0]:
        raise ValueError("CNN inputs and targets must have shapes (batch, features, window) and (batch,).")
    return inputs, targets


def train_epoch(model, adapter, optimizer, loss_fn, batch_size, generator):
    """Train one epoch, shuffling only sample order within the train partition."""
    model.train()
    order = torch.randperm(len(adapter), generator=generator).numpy()
    loss_sum = 0.0
    for start in range(0, len(order), batch_size):
        batch = adapter.get_batch(order[start:start + batch_size])
        inputs, targets = _tensor_batch(batch)
        optimizer.zero_grad(set_to_none=True)
        predictions = model(inputs)
        if predictions.shape != targets.shape:
            raise ValueError("CNN predictions must have the same (batch,) shape as targets.")
        loss = loss_fn(predictions, targets)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite training loss.")
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(targets)
    return loss_sum / len(adapter)


@torch.inference_mode()
def validate_epoch(model, adapter, loss_fn, batch_size):
    """Compute sample-weighted validation MSE without updating model weights."""
    model.eval()
    loss_sum = 0.0
    for batch in adapter.iter_batches(batch_size):
        inputs, targets = _tensor_batch(batch)
        predictions = model(inputs)
        if predictions.shape != targets.shape:
            raise ValueError("CNN predictions must have the same (batch,) shape as targets.")
        loss = loss_fn(predictions, targets)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite validation loss.")
        loss_sum += loss.item() * len(targets)
    value = loss_sum / len(adapter)
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite validation loss.")
    return value


def train_prepared_model(
    prepared,
    *,
    epochs=20,
    batch_size=64,
    learning_rate=0.001,
    patience=5,
    conv_channels=(32, 64),
):
    """Train a model from an existing shared preparation and persist its best checkpoint."""
    if (not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1
            or not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1
            or not isinstance(patience, int) or isinstance(patience, bool) or patience < 1
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("Epochs, batch size, patience and learning rate must be positive and finite.")
    if (not isinstance(conv_channels, tuple) or len(conv_channels) != 2
            or any(not isinstance(width, int) or isinstance(width, bool) or width < 1
                   for width in conv_channels)):
        raise ValueError("conv_channels must be a pair of positive integers.")

    dataset_id = prepared.dataset_id
    training = adapt_for_model(prepared.train, "cnn")
    validation = adapt_for_model(prepared.validation, "cnn")
    if not len(training) or not len(validation):
        raise ValueError("Training and validation must each contain at least one valid window.")

    seed = prepared.config.random_seed
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)

    architecture = {
        "n_features": len(prepared.feature_names),
        "window_size": prepared.config.window_size,
        "conv_channels": conv_channels,
    }
    expected_shape = (len(training), architecture["n_features"], architecture["window_size"])
    if training.shape != expected_shape or validation.shape[1:] != expected_shape[1:]:
        raise ValueError(
            "Shared CNN adapter dimensions disagree with the prepared feature schema/window: "
            f"train={training.shape}, validation={validation.shape}, expected={expected_shape}."
        )

    model = GasCNN(**architecture).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    run = create_experiment(
        "cnn",
        dataset_id,
        prepared=prepared,
        objective="Same-hour gas concentration estimation, with validation-based checkpoint selection",
        model_hyperparameters=architecture,
        training_configuration={
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "patience": patience,
            "optimizer": "Adam",
            "loss": "MSELoss",
            "early_stopping_monitor": "validation_loss",
            "device": "cpu",
            "deterministic_algorithms": True,
            "torch_num_threads": 1,
            "shuffle_training": True,
        },
    )
    run.set_status("RUNNING")
    history = []
    best_loss = math.inf
    best_epoch = 0
    best_weights = None
    early_stopping_epoch = None

    try:
        print(
            f"{dataset_id.upper()}: {len(training)} training windows, "
            f"{len(validation)} validation windows.",
            flush=True,
        )
        for epoch in range(1, epochs + 1):
            started_at = perf_counter()
            train_loss = train_epoch(model, training, optimizer, loss_fn, batch_size, generator)
            validation_loss = validate_epoch(model, validation, loss_fn, batch_size)
            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "epoch_duration_seconds": perf_counter() - started_at,
            })
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | train MSE {train_loss:.6f} | "
                f"val MSE {validation_loss:.6f}",
                flush=True,
            )

            if validation_loss < best_loss:
                best_loss = validation_loss
                best_epoch = epoch
                best_weights = deepcopy(model.state_dict())
            elif epoch - best_epoch >= patience:
                early_stopping_epoch = epoch
                print(f"Early stopping at epoch {epoch}.", flush=True)
                break

        if best_weights is None:
            raise RuntimeError("Training completed without a finite validation checkpoint.")
        model.load_state_dict(best_weights)
        losses = pd.DataFrame(history)
        losses["is_best_epoch"] = losses["epoch"].eq(best_epoch)
        run.save_history(losses)
        run.save_torch_checkpoint(model.state_dict(), architecture_configuration=architecture)
        run.save_preparation(prepared)
        run.save_json("training_summary", "training_summary.json", {
            "training_windows": len(training),
            "validation_windows": len(validation),
            "epochs_completed": len(losses),
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "early_stopping_epoch": early_stopping_epoch,
            "training_and_validation_seconds": float(losses["epoch_duration_seconds"].sum()),
        })
        run.set_status("COMPLETED")
    except (Exception, KeyboardInterrupt) as error:
        run.set_status("FAILED", failure_reason=f"{type(error).__name__}: {error}")
        raise

    print(f"Best epoch: {best_epoch} | val MSE {best_loss:.6f}")
    print(f"Results: {run.directory}")
    return run


def train_model(
    dataset_id,
    benchmark_config,
    *,
    epochs=20,
    batch_size=64,
    learning_rate=0.001,
    patience=5,
):
    """Prepare one task with the shared pipeline, then train its CNN."""
    prepared = prepare_dataset(dataset_id, config=benchmark_config)
    return train_prepared_model(
        prepared,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        patience=patience,
    )


def main():
    benchmark_path = PROJECT_ROOT / "configs" / "shared_benchmark.json"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=benchmark["datasets"],
        nargs="+",
        default=benchmark["datasets"],
        help="One or more tasks; defaults to all four shared benchmark tasks.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    config = TimeSeriesConfig(**benchmark["time_series"])
    for dataset_id in args.dataset:
        train_model(
            dataset_id,
            config,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            patience=args.patience,
        )


if __name__ == "__main__":
    main()
