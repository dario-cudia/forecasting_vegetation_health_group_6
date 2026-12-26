"""F-MODEL.1 `DummyPersistence` (owner C): fake di modello, MAI nei risultati.

q50 = last per ogni query, q10/q90 = q50 -/+ offset fisso, tutto nella scala dei target
standardizzati. Serve a provare valutatore ed export (C) e il training loop (B) su un
modello banale. Si attiva solo con `model.name: dummy_persistence`.

Ha un solo parametro, `shift` (3,), inizializzato a zero e sommato a tutti i quantili: a
inizializzazione l'uscita è la persistenza esatta, ma il loop di B può fare un passo di
ottimizzazione. Non è la baseline E0a (quella stima gli offset dai residui del fit).
"""
from __future__ import annotations

import torch
from torch import nn

from src.contracts import INDICES


class DummyPersistence(nn.Module):
    name = "dummy_persistence"

    def __init__(self, offset: float = 0.05):
        super().__init__()
        if offset < 0:
            raise ValueError(f"offset: deve essere >= 0, trovato {offset}")
        self.register_buffer("offsets", torch.tensor([-offset, 0.0, offset]))
        self.shift = nn.Parameter(torch.zeros(len(INDICES)))

    def forward(self, veg, last, wx, wx_valid, query_idx, horizon_days) -> torch.Tensor:
        R = query_idx.shape[1]
        median = (last + self.shift)[:, None, :].expand(-1, R, -1)  # B×R×3
        return median[..., None] + self.offsets  # B×R×3×3
