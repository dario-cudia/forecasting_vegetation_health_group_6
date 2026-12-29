"""Dataset delle finestre, pronto per il contratto.
Alla costruzione legge le aree, controlla le finestre, applica lo scaler e poi lo zero-fill, e tiene in
memoria tensori compatti. `dataset[i]` è un campione con le chiavi del `Batch` senza la dimensione B; il
padding lo fa `src.data.collate.collate`.

    dataset = load_subset("fit", cfg)
    loader = DataLoader(dataset, batch_size=256, shuffle=True, collate_fn=collate)

Le date dei target servono solo a costruire `query_idx` e `horizon_days`.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.config import Config, resolve_path
from src.contracts import N_WX, WX_FOURIER, WX_IS_FUTURE, WX_METEO, WX_MISSING, ContractError
from src.data.scaling import Scaler, load_scaler
from src.data.schema import (
    FOURIER, N_OBSERVATIONS, TRAIN_FOLDER, TRAIN_SPLIT, VEGETATION, WEATHER, WindowArea, Windows, check_windows,
    flatten, read_windows,
)
from src.data.split import load_splits, subset_ids, tile_of
from src.files import hash_ids, hash_split

DAYS_PER_UNIT = 30.0  # età e pendenze sono in unità di 30 giorni

_PER_WINDOW = ("veg", "last", "history_len", "future_len", "query_idx", "horizon_days", "y", "y_valid", "y_raw",
               "last_raw")


def slow_features(observations: torch.Tensor, ages_days: torch.Tensor) -> torch.Tensor:
    """N×3×3 indici standardizzati (osservazione, indice) e N×3 età in giorni -> N×18.

    9 valori (osservazione → indice), 3 età / 30, 6 pendenze per 30 giorni (intervallo → indice).
    """
    ages = ages_days / DAYS_PER_UNIT
    steps = ages[:, :-1] - ages[:, 1:]  # le età calano: distanza fra osservazioni, in unità di 30 giorni
    if not (steps > 0).all():
        raise ContractError("osservazioni storiche con date non strettamente crescenti")
    slopes = observations.diff(dim=1) / steps[..., None]
    return torch.cat([observations.flatten(1), ages, slopes.flatten(1)], dim=1)


def _weather(w: Windows, scaler) -> torch.Tensor:
    """D×23: meteo normalizzato con zero dove manca, Fourier, flag di mancanza, flag futuro."""
    missing = torch.from_numpy(w.missing[:, WEATHER])
    wx = torch.empty(len(w.days), N_WX)
    values = scaler.transform_weather(torch.from_numpy(w.values[:, WEATHER]).double())
    wx[:, WX_METEO] = values.masked_fill(missing, 0.0).float()
    wx[:, WX_FOURIER] = torch.from_numpy(w.values[:, FOURIER])
    wx[:, WX_MISSING] = missing.float()
    wx[:, WX_IS_FUTURE] = torch.from_numpy(w.is_future).float()
    return wx


def _window_tensors(w: Windows, scaler) -> dict[str, torch.Tensor]:
    n = len(w.ids)
    rows = np.flatnonzero(w.observed).reshape(n, N_OBSERVATIONS)  # tre per finestra, verificato prima
    raw = torch.from_numpy(w.values[rows][..., VEGETATION]).double()
    origin = w.days[w.start[:-1] + w.history_len - 1]
    ages = torch.from_numpy((origin[:, None] - w.days[rows]).astype(np.int64)).double()
    target = torch.from_numpy(w.target).double()
    return {
        "veg": slow_features(scaler.transform_vegetation(raw), ages).float(),
        "last": scaler.transform_targets(raw[:, -1]).float(),
        "history_len": torch.from_numpy(w.history_len).long(),
        "future_len": torch.from_numpy(w.length - w.history_len).long(),
        "query_idx": torch.from_numpy(w.query).long(),
        "horizon_days": torch.from_numpy((w.target_days - w.days[rows[:, -1:]]).astype(np.int64)),
        "y": scaler.transform_targets(target).float(),
        "y_valid": torch.isfinite(target),
        "y_raw": target.float(),
        "last_raw": raw[:, -1].float(),
    }


class VegetationDataset(Dataset):
    """Finestre di una o più aree. `scaler`: `Scaler` stimato sul fit (o `IdentityScaler` nei test)."""

    def __init__(
        self, areas: Iterable[WindowArea], scaler, *, ids: Sequence[str] | None = None, split: str = TRAIN_SPLIT
    ) -> None:
        """Senza `ids` si prendono tutte le finestre; `areas` può essere un generatore."""
        wanted: dict[str, list[int]] = {}
        for sample_id in ids if ids is not None else ():
            prefix, name, row = sample_id.split("/")
            if prefix != split:
                raise ContractError(f"dataset: {sample_id} non appartiene allo split {split!r}")
            wanted.setdefault(name, []).append(int(row))

        found: list[str] = []
        weather, lengths, windows = [], [], []
        for area in areas:
            if ids is not None and area.name not in wanted:
                continue
            rows = wanted.get(area.name)
            if rows and max(rows) >= len(area.target):
                raise ContractError(f"dataset: {area.name} ha {len(area.target)} finestre, richiesta la {max(rows)}")
            w = flatten(area, rows, split)
            check_windows(w)
            found += w.ids
            weather.append(_weather(w, scaler))
            lengths.append(w.length)
            windows.append(_window_tensors(w, scaler))
        self.ids = found if ids is None else list(ids)
        position = {s: i for i, s in enumerate(found)}
        if not found or len(position) != len(found) or position.keys() != set(self.ids):
            absent = sorted(set(self.ids) - position.keys())
            raise ContractError(f"dataset: finestre assenti, ripetute o nessuna; assenti {absent[:5]}")

        order = torch.tensor([position[s] for s in self.ids])
        ends = torch.from_numpy(np.cumsum(np.concatenate(lengths)))
        self._end = ends[order]
        self._wx = torch.cat(weather)
        self._windows = {k: torch.cat([t[k] for t in windows])[order] for k in _PER_WINDOW}

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict:
        sample = {k: v[i] for k, v in self._windows.items()}
        end = int(self._end[i])
        start = end - int(sample["history_len"] + sample["future_len"])
        return {**sample, "wx": self._wx[start:end], "sample_id": self.ids[i]}


def read_areas(folder: str | Path, ids: Iterable[str]) -> Iterable[WindowArea]:
    """Le sole aree che contengono le finestre `ids`, lette una alla volta."""
    for name in sorted({tile_of(s) for s in ids}):
        yield read_windows(Path(folder) / f"{name}.npz")


def load_subset(subset: str, cfg: Config, *, scaler: Scaler | None = None) -> VegetationDataset:
    """Subset interno ("fit", "val_spatial", "val_temporal", "calibration", "refit") con i path della config.

    Lo scaler di default è quello del tuning in `paths.scaler`, verificato contro split e finestre di fit.
    Per il refit passare quello stimato sul refit.
    """
    if cfg.data.source != "real":
        raise ContractError(f"dataset: data.source {cfg.data.source!r}, qui si leggono solo dati reali")
    if cfg.preprocessing.use_past_clouds:
        raise NotImplementedError("use_past_clouds (variante E11a) non è implementata: il contratto ha 23 canali")
    splits = load_splits(resolve_path(cfg.paths.splits))
    if scaler is None:
        if subset == "refit":
            raise ContractError("dataset: per il refit serve lo scaler stimato sulle finestre del refit")
        scaler = load_scaler(resolve_path(cfg.paths.scaler), split_hash=hash_split(splits),
                             fit_ids_hash=hash_ids(subset_ids(splits, "fit")))
    ids = subset_ids(splits, subset)
    return VegetationDataset(read_areas(resolve_path(cfg.paths.data_root) / TRAIN_FOLDER, ids), scaler, ids=ids)
