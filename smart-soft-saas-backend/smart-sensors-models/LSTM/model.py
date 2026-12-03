"""Independent-window, causal two-stage LSTM regression."""
from dataclasses import asdict, dataclass
import torch
from torch import nn

@dataclass(frozen=True)
class ModelConfig:
    input_size: int
    hidden_size: int = 64
    second_hidden_size: int = 32
    dense_size: int = 16
    dropout: float = .2
    recurrent_layers: int = 1

    def __post_init__(self):
        if min(self.input_size, self.hidden_size, self.second_hidden_size, self.dense_size, self.recurrent_layers) < 1:
            raise ValueError('Layer dimensions must be positive.')
        if not 0 <= self.dropout < 1:
            raise ValueError('Dropout must be in [0,1).')

class LSTMRegressor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.first = nn.LSTM(config.input_size, config.hidden_size, config.recurrent_layers, batch_first=True)
        self.dropout = nn.Dropout(config.dropout)
        self.second = nn.LSTM(config.hidden_size, config.second_hidden_size, config.recurrent_layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(config.second_hidden_size, config.dense_size), nn.ReLU(), nn.Linear(config.dense_size, 1))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] < 1 or x.shape[2] != self.config.input_size:
            raise ValueError('Expected (batch, nonempty time, configured features).')
        if not x.is_floating_point() or not torch.isfinite(x).all():
            raise ValueError('Inputs must be finite floating point values.')
        x, _ = self.first(x)
        x, _ = self.second(self.dropout(x))
        return self.head(x[:, -1]).squeeze(-1)

    def configuration(self):
        return asdict(self.config)

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def architecture_summary(self):
        return {'architecture':str(self),'configuration':self.configuration(),
                'trainable_parameters':self.parameter_count(),'input_shape':['batch','time',self.config.input_size],
                'output_shape':['batch'],'hidden_state_policy':'Reset for each independent window'}
