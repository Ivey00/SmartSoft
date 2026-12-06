"""LSTM settings; the shared benchmark remains authoritative."""
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import os
import random
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
if os.environ.get('SMARTSOFT_ENV','development') != 'production':
    os.environ['MPLCONFIGDIR'] = str(HERE / '.cache' / 'matplotlib')
    # Plotting belongs to local analysis/training, never production inference.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
ROOT = next(p for p in HERE.parents if (p / 'configs/shared_benchmark.json').is_file())
sys.path.insert(0, str(ROOT / 'smart-soft-saas-backend'))
from utils.config import TimeSeriesConfig

TASKS = ('co', 'nox', 'so2', 'o3')

def benchmark():
    return TimeSeriesConfig(**json.loads((ROOT / 'configs/shared_benchmark.json').read_text())['time_series'])

@dataclass
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = .001
    patience: int = 10
    weight_decay: float = 0.
    gradient_clip: float = 1.
    seed: int = 42
    device: str = 'auto'
    threads: int = 2

    def __post_init__(self):
        if min(self.epochs, self.batch_size, self.patience, self.threads) < 1:
            raise ValueError('Epochs, batch size, patience and threads must be positive.')
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.gradient_clip <= 0:
            raise ValueError('Invalid optimization settings.')

def setup(config):
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.threads)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu') if config.device == 'auto' else torch.device(config.device)
