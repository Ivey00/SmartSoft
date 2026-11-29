"""Explicitly synthetic fixtures only; no predictions from trained SmartSoft models."""

import numpy as np
import pandas as pd


def synthetic_predictions(n: int = 96, *, stations: tuple[str, ...] = ("A",), model_id: str = "SYNTHETIC-estimator-A", seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for station in stations:
        times = pd.date_range("2024-01-01", periods=n, freq="h")
        actual = 10 + 3 * np.sin(np.arange(n) * np.pi / 12)
        predicted = actual + rng.normal(0, .2, n)
        rows.append(pd.DataFrame({"timestamp": times, "station": station, "dataset_id": "SYNTHETIC-co",
            "model_id": model_id, "partition": "validation", "actual": actual, "predicted": predicted,
            "residual": actual - predicted, "target_unit": "synthetic units",
            "sample_id": [f"synthetic|{station}|{index}" for index in range(n)], "synthetic_demo": True}))
    return pd.concat(rows, ignore_index=True)


def synthetic_history() -> pd.DataFrame:
    """Twelve discrete toy records, never interpolated into extra epochs."""
    return pd.DataFrame({"epoch": np.arange(1, 13),
        "train_loss": [1,.85,.7,.6,.5,.45,.39,.35,.3,.27,.25,.23],
        "validation_loss": [1.1,.92,.78,.67,.6,.57,.55,.54,.56,.57,.59,.61],
        "learning_rate": [.01]*6 + [.005]*6, "epoch_duration_seconds": [.1]*12,
        "is_best_epoch": [False]*7 + [True] + [False]*4})
