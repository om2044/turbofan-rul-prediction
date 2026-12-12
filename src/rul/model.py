"""PyTorch port of Sahoo's FD001 LSTM."""

import torch
from torch import nn


class ReferenceLSTM(nn.Module):
    def __init__(self, window: int = 30, features: int = 14):
        super().__init__()
        self.window = window
        self.features = features
        self.recurrent = nn.ModuleList([
            nn.LSTM(features, 128, batch_first=True),
            nn.LSTM(128, 64, batch_first=True),
            nn.LSTM(64, 32, batch_first=True),
        ])
        self.head = nn.Sequential(nn.Linear(32, 96), nn.ReLU(), nn.Linear(96, 128), nn.ReLU(), nn.Linear(128, 1))
        self.initialize()

    def initialize(self):
        with torch.no_grad():
            for layer in self.recurrent:
                nn.init.xavier_uniform_(layer.weight_ih_l0)
                nn.init.orthogonal_(layer.weight_hh_l0)
                layer.bias_ih_l0.zero_()
                layer.bias_ih_l0[layer.hidden_size : 2 * layer.hidden_size].fill_(1)
                # PyTorch adds two biases where Keras learns one.
                layer.bias_hh_l0.zero_().requires_grad_(False)
            for layer in self.head:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        if sequence.ndim != 3 or sequence.shape[1:] != (self.window, self.features):
            raise ValueError(f"Expected (batch, {self.window}, {self.features})")
        for layer in self.recurrent:
            sequence, _ = layer(sequence)
        return self.head(sequence[:, -1, :]).squeeze(-1)
