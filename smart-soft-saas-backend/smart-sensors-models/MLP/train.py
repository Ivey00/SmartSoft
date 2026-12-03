"""Train the MLP on the shared benchmark and select weights on validation MSE."""

import argparse
from copy import deepcopy
import json
import math
from time import perf_counter

import pandas as pd
import torch
from torch import nn

from model import GasMLP
from utils.config import PROJECT_ROOT, TimeSeriesConfig
from utils.data_pipeline import prepare_dataset
from utils.model_adapters import adapt_for_model
from utils.persistence import create_experiment


def train_epoch(model, adapter, optimizer, loss_fn, batch_size, generator):
    """Shuffle only the training sample order, using a dedicated seeded generator."""
    model.train()
    loss_sum = 0.0
    order = torch.randperm(len(adapter), generator=generator).numpy()
    for start in range(0, len(order), batch_size):
        batch = adapter.get_batch(order[start:start + batch_size])
        inputs = torch.from_numpy(batch.inputs)
        targets = torch.as_tensor(batch.targets, dtype=inputs.dtype)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(inputs), targets)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite training loss.")
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(targets)
    return loss_sum / len(adapter)


@torch.inference_mode()
def validate_epoch(model, adapter, loss_fn, batch_size):
    """Compute the mean squared error over all validation samples."""
    model.eval()
    loss_sum = 0.0
    for batch in adapter.iter_batches(batch_size):
        inputs = torch.from_numpy(batch.inputs)
        targets = torch.as_tensor(batch.targets, dtype=inputs.dtype)
        loss_sum += loss_fn(model(inputs), targets).item() * len(targets)
    loss = loss_sum / len(adapter)
    if not math.isfinite(loss):
        raise FloatingPointError("Non-finite validation loss.")
    return loss


def train_model(dataset_id, benchmark_config, *, epochs, batch_size, learning_rate, patience):
    prepared = prepare_dataset(dataset_id, config=benchmark_config)
    return train_prepared_model(prepared, epochs=epochs, batch_size=batch_size,
                                learning_rate=learning_rate, patience=patience)


def train_prepared_model(prepared, *, epochs, batch_size, learning_rate, patience, hidden_dims=(64, 32)):
    if min(epochs, batch_size, patience) < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Epochs, batch size, patience and learning rate must be positive and finite.")

    dataset_id = prepared.dataset_id
    training = adapt_for_model(prepared.train, "mlp")
    validation = adapt_for_model(prepared.validation, "mlp")
    if not len(training) or not len(validation):
        raise ValueError("Training and validation must each contain at least one valid window.")

    seed = prepared.config.random_seed
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    architecture = {"input_dim": training.shape[1], "hidden_dims": hidden_dims}
    model = GasMLP(**architecture)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    run = create_experiment(
        "mlp", dataset_id, prepared=prepared,
        objective="Same-hour gas concentration estimation, with validation-based checkpoint selection",
        model_hyperparameters=architecture,
        training_configuration={
            "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
            "patience": patience, "optimizer": "Adam", "loss": "MSELoss",
            "early_stopping_monitor": "validation_loss", "device": "cpu",
            "deterministic_algorithms": True, "torch_num_threads": 1, "shuffle_training": True,
        },
    )
    run.set_status("RUNNING")
    history = []
    best_loss = math.inf
    best_epoch = 0
    best_weights = None
    early_stopping_epoch = None

    try:
        print(f"{dataset_id.upper()}: {len(training)} training windows, {len(validation)} validation windows.", flush=True)
        for epoch in range(1, epochs + 1):
            started_at = perf_counter()
            train_loss = train_epoch(model, training, optimizer, loss_fn, batch_size, generator)
            validation_loss = validate_epoch(model, validation, loss_fn, batch_size)
            history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss,
                            "epoch_duration_seconds": perf_counter() - started_at})
            print(f"Epoch {epoch:02d}/{epochs:02d} | train MSE {train_loss:.6f} | val MSE {validation_loss:.6f}", flush=True)

            if validation_loss < best_loss:
                best_loss = validation_loss
                best_epoch = epoch
                best_weights = deepcopy(model.state_dict())
            elif epoch - best_epoch >= patience:
                early_stopping_epoch = epoch
                print(f"Early stopping at epoch {epoch}.", flush=True)
                break

        model.load_state_dict(best_weights)
        losses = pd.DataFrame(history)
        losses["is_best_epoch"] = losses["epoch"].eq(best_epoch)
        run.save_history(losses)
        run.save_torch_checkpoint(model.state_dict(), architecture_configuration=architecture)
        run.save_preparation(prepared)
        run.save_json("training_summary", "training_summary.json", {
            "training_windows": len(training), "validation_windows": len(validation),
            "epochs_completed": len(losses), "best_epoch": best_epoch,
            "best_validation_loss": best_loss, "early_stopping_epoch": early_stopping_epoch,
            "training_and_validation_seconds": float(losses["epoch_duration_seconds"].sum()),
        })
        run.set_status("COMPLETED")
    except (Exception, KeyboardInterrupt) as error:
        run.set_status("FAILED", failure_reason=f"{type(error).__name__}: {error}")
        raise

    print(f"Best epoch: {best_epoch} | val MSE {best_loss:.6f}")
    print(f"Results: {run.directory}")
    return run


def main():
    benchmark = json.loads((PROJECT_ROOT / "configs" / "shared_benchmark.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=benchmark["datasets"], default="co")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=2)
    args = parser.parse_args()
    train_model(args.dataset, TimeSeriesConfig(**benchmark["time_series"]), epochs=args.epochs,
                batch_size=args.batch_size, learning_rate=args.learning_rate, patience=args.patience)


if __name__ == "__main__":
    main()
