"""Feature derivate dagli ingressi del contratto.

Partono dai tensori del `Batch`, quindi reti e LightGBM usano la stessa implementazione e il contratto non
cambia:

    aggregate_at_queries  136 aggregati causali per giorno richiesto, per E0b, E1, E2 ed E2F
    veg_daily_sparse      indici storici sulla griglia giornaliera, per E3
    aggregates_table      gli stessi aggregati come DataFrame (sample_id, query), per `LightGBMBaseline`

Il meteo futuro entra solo fino al giorno richiesto compreso. Le varianti senza meteo futuro (E1, E2) usano
`use_future_weather=False`: aggregati a zero con quota valida zero, il calendario resta.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.contracts import INDICES, WX_FOURIER, WX_IS_FUTURE, WX_METEO, WX_MISSING, gather_days
from src.data.collate import collate
from src.data.dataset import DAYS_PER_UNIT, VegetationDataset, read_areas
from src.data.scaling import WEATHER_FEATURES
from src.data.schema import N_OBSERVATIONS
from src.models.gru import mask_future_weather

_FOURIER = tuple(f"{f}{k}" for k in (1, 2, 3) for f in ("sin", "cos"))
STATISTICS = ("mean", "std", "min", "max", "last", "valid_share")
AGGREGATE_NAMES = (
    *(f"veg_{v}_obs{i}" for i in (1, 2, 3) for v in INDICES),
    *(f"age_obs{i}" for i in (1, 2, 3)),
    *(f"slope_{v}_{i}" for i in (1, 2) for v in INDICES),
    *(f"last_{v}" for v in INDICES),
    "horizon",
    *(f"query_{f}" for f in _FOURIER),
    *(f"{part}_mean_{f}" for part in ("history", "future") for f in _FOURIER),
    *(f"{part}_{w}_{s}" for part in ("history", "future") for s in STATISTICS for w in WEATHER_FEATURES),
)
N_AGGREGATES = len(AGGREGATE_NAMES)  # 136


def _statistics(x: torch.Tensor, ok: torch.Tensor, days: torch.Tensor) -> torch.Tensor:
    """x B×1×L×8, ok B×R×L×8 (valore usabile), days B×R×L (giorno della finestra) -> B×R×48.

    Media, deviazione standard di popolazione, minimo, massimo, ultimo valore valido e quota valida; le
    prime cinque valgono zero se non c'è nessun valore.
    """
    count = ok.sum(dim=2)
    empty = count == 0
    n = count.clamp(min=1)
    x = x.expand_as(ok)
    mean = torch.where(ok, x, 0.0).sum(dim=2) / n
    std = (torch.where(ok, x - mean[:, :, None], 0.0).square().sum(dim=2) / n).sqrt()
    low = torch.where(ok, x, torch.inf).amin(dim=2).masked_fill(empty, 0.0)
    high = torch.where(ok, x, -torch.inf).amax(dim=2).masked_fill(empty, 0.0)
    position = torch.arange(x.shape[2], device=x.device)[None, None, :, None]
    latest = torch.where(ok, position, 0).amax(dim=2, keepdim=True)
    last = x.gather(2, latest).squeeze(2).masked_fill(empty, 0.0)
    share = count / days.sum(dim=2, keepdim=True).clamp(min=1)
    return torch.cat([mean, std, low, high, last, share], dim=-1)


def aggregate_at_queries(
    veg: torch.Tensor, last: torch.Tensor, wx: torch.Tensor, wx_valid: torch.Tensor,
    query_idx: torch.Tensor, horizon_days: torch.Tensor, *, use_future_weather: bool = True,
) -> torch.Tensor:
    """B×R×136 nell'ordine di AGGREGATE_NAMES, dagli stessi argomenti del `forward`."""
    if not use_future_weather:
        wx = mask_future_weather(wx)
    B, R = query_idx.shape
    L = wx.shape[1]
    is_future = wx[..., WX_IS_FUTURE] > 0.5
    history = (wx_valid & ~is_future)[:, None, :].expand(B, R, L)
    until_query = torch.arange(L, device=wx.device)[None, None, :] <= query_idx[..., None]
    future = (wx_valid & is_future)[:, None, :] & until_query

    weather, fourier = wx[:, None, :, WX_METEO], wx[..., WX_FOURIER]
    available = (wx[:, None, :, WX_MISSING] < 0.5)
    fourier_means, statistics = [], []
    for days in (history, future):
        weight = days.to(wx.dtype)
        fourier_means.append(weight @ fourier / weight.sum(dim=2, keepdim=True).clamp(min=1))
        statistics.append(_statistics(weather, available & days[..., None], days))
    return torch.cat([
        veg[:, None, :].expand(-1, R, -1),
        last[:, None, :].expand(-1, R, -1),
        horizon_days[..., None].to(wx.dtype) / DAYS_PER_UNIT,
        gather_days(fourier, query_idx, wx_valid),
        *fourier_means,
        *statistics,
    ], dim=-1)


def veg_daily_sparse(veg: torch.Tensor, wx: torch.Tensor, wx_valid: torch.Tensor) -> torch.Tensor:
    """B×L×6: i 3 indici standardizzati nei giorni osservati e zero altrove, poi 3 flag di mancanza.

    I flag valgono 1 dove l'indice manca, come quelli del meteo: tutti i giorni futuri e il padding. Le
    posizioni si ricavano dalle età in `veg`, contate dall'ultimo giorno di storia.
    """
    history_len = (wx_valid & (wx[..., WX_IS_FUTURE] < 0.5)).sum(dim=1, keepdim=True)
    ages = (veg[:, 9:12] * DAYS_PER_UNIT).round().long()
    index = (history_len - 1 - ages)[..., None].expand(-1, -1, len(INDICES))
    values = wx.new_zeros(*wx.shape[:2], len(INDICES))
    observations = veg[:, :9].unflatten(1, (N_OBSERVATIONS, len(INDICES))).to(wx.dtype)
    missing = torch.ones_like(values)
    return torch.cat([values.scatter(1, index, observations), missing.scatter(1, index, 0.0)], dim=-1)


def aggregates_table(
    dataset: VegetationDataset, *, use_future_weather: bool = True, batch_size: int = 1024
) -> pd.DataFrame:
    """Una riga per (sample_id, query) e una colonna per aggregato: l'ingresso di `LightGBMBaseline`."""
    blocks, ids, n_queries = [], [], 0
    for batch in DataLoader(dataset, batch_size=batch_size, collate_fn=collate):
        inputs = (batch[k] for k in ("veg", "last", "wx", "wx_valid", "query_idx", "horizon_days"))
        values = aggregate_at_queries(*inputs, use_future_weather=use_future_weather)
        n_queries = values.shape[1]
        blocks.append(values.flatten(0, 1).numpy())
        ids += batch["sample_id"]
    index = pd.MultiIndex.from_product([ids, range(n_queries)], names=["sample_id", "query"])
    return pd.DataFrame(np.concatenate(blocks), index=index, columns=list(AGGREGATE_NAMES))


def features_for(scaler, *, use_future_weather: bool = True) -> Callable[[Path, pd.DataFrame], pd.DataFrame]:
    """La funzione che `src.evaluate.lightgbm_loader` chiede: (cartella dello split, finestre) -> aggregati."""

    def build(folder: Path, windows: pd.DataFrame) -> pd.DataFrame:
        ids = list(dict.fromkeys(windows["sample_id"]))
        dataset = VegetationDataset(read_areas(folder, ids), scaler, ids=ids, split=ids[0].split("/")[0])
        return aggregates_table(dataset, use_future_weather=use_future_weather)

    return build
