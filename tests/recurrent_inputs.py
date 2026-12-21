"""Ingressi e testa minima per provare i modelli ricorrenti senza dati reali né la testa di B."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.functional import softplus

from src.contracts import MODEL_INPUT_KEYS, WX_FOURIER, WX_IS_FUTURE, WX_METEO, WX_MISSING

HISTORY, FUTURE = (12, 9, 15), (20, 16, 11)
QUERIES = ((3, 8, 17), (0, 7, 15), (2, 5, 10))  # posizioni nel futuro


class StandInHead(nn.Module):
    """Sostituto della NonCrossingQuantileHead di B: stessa forma, nessuna inizializzazione speciale."""

    def __init__(self, in_features: int = 128) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, 9)

    def forward(self, features, last):
        raw = self.linear(features).unflatten(-1, (3, 3))
        q50 = last[:, None, :] + raw[..., 0]
        return torch.stack([q50 - softplus(raw[..., 1]), q50, q50 + softplus(raw[..., 2])], dim=-1)


def make_inputs(seed: int = 0) -> dict:
    """Batch che passa check_batch: 3 finestre di lunghezza diversa, meteo casuale con mancanti."""
    g = torch.Generator().manual_seed(seed)
    history, future = torch.tensor(HISTORY), torch.tensor(FUTURE)
    n_real = history + future
    B, L = len(HISTORY), int(n_real.max())
    days = torch.arange(L)[None, :]
    wx_valid = days < n_real[:, None]
    is_future = (days >= history[:, None]) & wx_valid

    missing = (torch.rand(B, L, 8, generator=g) < 0.1) | ~wx_valid[..., None]
    wx = torch.zeros(B, L, 23)
    wx[..., WX_METEO] = torch.randn(B, L, 8, generator=g).masked_fill(missing, 0.0)
    wx[..., WX_FOURIER] = torch.randn(B, L, 6, generator=g) * wx_valid[..., None]
    wx[..., WX_MISSING] = missing.float()
    wx[..., WX_IS_FUTURE] = is_future.float()

    pos = torch.tensor(QUERIES)
    y = torch.randn(B, 3, 3, generator=g)
    return {
        "veg": torch.randn(B, 18, generator=g),
        "last": torch.randn(B, 3, generator=g),
        "wx": wx,
        "wx_valid": wx_valid,
        "history_len": history,
        "future_len": future,
        "query_idx": history[:, None] + pos,
        "horizon_days": pos + 1,
        "y": y,
        "y_valid": torch.ones(B, 3, 3, dtype=torch.bool),
        "y_raw": y.clone(),
        "last_raw": torch.rand(B, 3, generator=g),
        "sample_id": [f"train/29SND/{i}" for i in range(B)],
    }


def run(model, batch):
    return model(**{k: batch[k] for k in MODEL_INPUT_KEYS})
