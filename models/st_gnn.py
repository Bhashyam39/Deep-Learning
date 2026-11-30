"""Spatiotemporal graph message passing and learned correction."""
import torch
from torch import nn


class SpatiotemporalGNN(nn.Module):
    """Shared messages on space–time edges and a learned residual decoder."""

    def __init__(self):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(9, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU())
        self.decoder = nn.Sequential(nn.Linear(21, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, x, edges, weights):
        expanded_query = x[:, None, :].expand(-1, edges.shape[1], -1)
        messages = self.message(torch.cat((expanded_query, edges), dim=-1))
        pooled = (messages * weights[:, :, None]).sum(dim=1)
        prior = (edges[:, :, 4] * weights).sum(dim=1, keepdim=True)
        return prior + self.decoder(torch.cat((x, pooled, prior), dim=1))
