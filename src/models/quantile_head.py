"""Testa a quantili condivisa tra le query."""

import math

import torch
from torch import nn
from torch.nn.functional import softplus


class NonCrossingQuantileHead(nn.Module):
    """Produce quantili ordinati nella scala standardizzata dei target."""

    def __init__(self, in_features: int = 128, residual: bool = True) -> None:
        super().__init__()
        self.residual = residual
        self.heads = nn.ModuleList(nn.Linear(in_features, 3) for _ in range(3))

        offset_bias = math.log(math.expm1(0.5))
        for head in self.heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            nn.init.constant_(head.bias[1:], offset_bias)

    def forward(self, features: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        """Da features B×R×H e last B×3 a predizioni B×R×3×3.

        Gli ultimi due assi seguono l'ordine NDVI, GNDVI, EVI e 0.1, 0.5, 0.9.
        L'ultima osservazione contribuisce alla mediana solo in modalità residuale.
        """
        raw = torch.stack([head(features) for head in self.heads], dim=-2)
        q50 = raw[..., 0]
        if self.residual:
            q50 = last[:, None, :] + q50

        q10 = q50 - softplus(raw[..., 1])
        q90 = q50 + softplus(raw[..., 2])
        return torch.stack([q10, q50, q90], dim=-1)
