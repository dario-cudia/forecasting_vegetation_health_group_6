"""
Stessa interfaccia di `src.data.scaling.Scaler`. Nei test tiene i valori in scala grezza, così quelli attesi
si calcolano a mano.
"""
from __future__ import annotations

import torch


class IdentityScaler:
    def transform_weather(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def transform_vegetation(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def transform_targets(self, y_raw: torch.Tensor) -> torch.Tensor:
        return y_raw

    def inverse_targets(self, y: torch.Tensor) -> torch.Tensor:
        return y

    def inverse_predictions(self, pred: torch.Tensor) -> torch.Tensor:
        return pred
