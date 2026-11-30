"""Coordinate neural network architecture shared by the MLP and PINN."""
from torch import nn


class ThermalMLP(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        width = 4
        for _ in range(4):
            layers.extend([nn.Linear(width, 64), nn.Tanh()])
            width = 64
        layers.append(nn.Linear(64, 1))
        self.network = nn.Sequential(*layers)
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.network(x)
