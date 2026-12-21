"""Modelli ricorrenti a una scala. E4a/E4b a due rami, scritti da C in prestito (owner B).

Due rami separati (Esperimenti §4, Architettura §3.1–3.4):

    slow   veg[18]    -> MLP 18→64→64                   tre osservazioni reali degli indici
    fast   wx[L×23]   -> GRU unidirezionale H=64        un passo al giorno, storia e futuro
                      -> stato del giorno richiesto -> proiezione V 64→64
    testa  [V, slow, orizzonte] -> MLP 144→128→128 -> testa a quantili

E4a ed E4b sono la stessa classe con gli stessi parametri. Cambia solo `use_future_weather`:
E4a azzera gli 8 valori meteo futuri e li segna mancanti, e tiene calendario e flag futuro. Così il
confronto E4b vs E4a (H4) misura il meteo futuro e non il numero di passi della GRU.

La GRU va solo in avanti e il padding è in coda: lo stato del giorno t dipende solo dai giorni ≤ t.

La testa a quantili arriva da fuori: qualunque modulo con `head(features, last) -> B×R×3×3`, dove
`features` è B×R×shared_hidden. Quella vera è la NonCrossingQuantileHead di B, residuale.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from src.contracts import N_VEG, N_WX, WX_IS_FUTURE, WX_METEO, WX_MISSING, gather_days

DAYS_PER_UNIT = 30.0  # l'orizzonte entra in unità di 30 giorni, come le età in `veg`


class Encoded(NamedTuple):
    slow: torch.Tensor  # B×veg_hidden
    states: torch.Tensor  # B×L×gru_hidden
    valid: torch.Tensor  # B×L bool, False sul padding


def mask_future_weather(wx: torch.Tensor) -> torch.Tensor:
    """Copia di `wx` senza meteo futuro: valori a 0 e flag di mancanza a 1, il resto invariato."""
    future = wx[..., WX_IS_FUTURE, None] > 0.5
    out = wx.clone()
    out[..., WX_METEO] = wx[..., WX_METEO].masked_fill(future, 0.0)
    out[..., WX_MISSING] = wx[..., WX_MISSING].masked_fill(future, 1.0)
    return out


def _mlp(n_in: int, n_hidden: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_in, n_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(n_hidden, n_hidden), nn.GELU()
    )


class DualPathway(nn.Module):
    def __init__(
        self,
        head: nn.Module,
        *,
        use_future_weather: bool,
        veg_hidden: int = 64,
        gru_hidden: int = 64,
        horizon_dim: int = 16,
        shared_hidden: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.use_future_weather = use_future_weather
        self.slow = _mlp(N_VEG, veg_hidden, dropout)
        self.gru = nn.GRU(N_WX, gru_hidden, num_layers=1, batch_first=True)
        self.value = nn.Linear(gru_hidden, gru_hidden)
        self.horizon = nn.Linear(1, horizon_dim)
        self.shared = _mlp(gru_hidden + veg_hidden + horizon_dim, shared_hidden, dropout)
        self.head = head

    def encode(self, veg: torch.Tensor, wx: torch.Tensor, wx_valid: torch.Tensor) -> Encoded:
        if not self.use_future_weather:
            wx = mask_future_weather(wx)
        states, _ = self.gru(wx)
        return Encoded(self.slow(veg), states, wx_valid)

    def predict_at(
        self, encoded: Encoded, last: torch.Tensor, query_idx: torch.Tensor, horizon_days: torch.Tensor
    ) -> torch.Tensor:
        """Previsione per i giorni richiesti; si può richiamare più volte sullo stesso `encoded`."""
        context = self.value(gather_days(encoded.states, query_idx, encoded.valid))
        slow = encoded.slow[:, None, :].expand(-1, query_idx.shape[1], -1)
        horizon = self.horizon(horizon_days[..., None].to(slow.dtype) / DAYS_PER_UNIT)
        return self.head(self.shared(torch.cat([context, slow, horizon], dim=-1)), last)

    def forward(self, veg, last, wx, wx_valid, query_idx, horizon_days) -> torch.Tensor:
        return self.predict_at(self.encode(veg, wx, wx_valid), last, query_idx, horizon_days)
