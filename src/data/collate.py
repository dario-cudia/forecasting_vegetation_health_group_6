"""Unione dei campioni in un `Batch` del contratto.

Storia e futuro di un campione sono già in fila, quindi il padding va solo in coda: valori 0, flag di
mancanza del meteo a 1, `wx_valid` falso.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

from src.contracts import N_WX, WX_MISSING, Batch


def collate(samples: Sequence[dict]) -> Batch:
    lengths = torch.tensor([s["wx"].shape[0] for s in samples])
    wx = torch.zeros(len(samples), int(lengths.max()), N_WX)
    wx[..., WX_MISSING] = 1.0
    for i, s in enumerate(samples):
        wx[i, : lengths[i]] = s["wx"]
    out = {k: torch.stack([s[k] for s in samples]) for k in samples[0] if k not in ("wx", "sample_id")}
    wx_valid = torch.arange(wx.shape[1])[None, :] < lengths[:, None]
    return Batch(**out, wx=wx, wx_valid=wx_valid, sample_id=[s["sample_id"] for s in samples])
