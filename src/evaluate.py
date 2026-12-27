"""Lettura delle aree e valutazione con le metriche ufficiali (owner C).

Settimana 1: formato del test nascosto. Ogni area è una coppia `<area>.npz` + `<area>.json`,
con `target` e `target_mask` (True = target mancante). Il nome dell'area è il nome del file,
usato come stringa opaca: tile Sentinel-2 in train, ID e OOD-T, cella di latitudine (es. `45.25`)
in OOD-S e nel test nascosto (protocol_decisions.md §6, PIANO_AZIONE.md).

Il lettore carica solo le chiavi che servono alla valutazione e non tocca mai `future_noise`.
`targets_table` costruisce la parte "verità" della tabella delle predizioni del contratto;
`evaluate_split` la passa al wrapper delle metriche ufficiali con la persistenza calcolata
sugli array grezzi.

Da completare nelle settimane 3–4 (Roadmap §10): manifest congelato, rifiuto di fake e run
sintetiche, scaler di ciascun modello.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import INDICES, ContractError
from src.metrics import TARGET_NAMES, last_observation
from src.metrics_wrapper import N_STEPS, naive_from_arrays, official_metrics

# Chiavi del .npz lette dal valutatore. future_noise è escluso di proposito.
REQUIRED_KEYS = ("history", "history_mask", "history_timestamps", "target", "target_mask", "target_timestamps")
HISTORY_COLUMNS = tuple(f"target_history_{name}" for name in TARGET_NAMES)
# Colonne della tabella delle predizioni che dipendono solo dai dati (manca run_id e i quantili).
TARGET_COLUMNS = ("sample_id", "query", "index", "target_date", "horizon_days", "y_raw", "y_valid", "last_raw")


@dataclass(frozen=True)
class Area:
    name: str  # nome del file senza estensione, mai interpretato
    feature_names: list[str]
    history: np.ndarray  # (N,) oggetti, ciascuno T×F float32, valori grezzi
    history_mask: np.ndarray  # (N,) oggetti, ciascuno T×F bool, True = mancante
    history_timestamps: np.ndarray  # (N,) oggetti, liste di T date ISO
    target: np.ndarray  # (N, 3 passi, 3 indici) float32
    target_mask: np.ndarray  # (N, 3, 3) bool, True = mancante
    target_timestamps: np.ndarray  # (N, 3) date ISO


def sample_ids(area: Area, split: str) -> list[str]:
    return [f"{split}/{area.name}/{row}" for row in range(area.target.shape[0])]


def _fail(path: Path, msg: str) -> None:
    raise ContractError(f"{path.name}: {msg}")


def read_area(npz_path: str | Path) -> Area:
    """Legge `<area>.npz` e il `<area>.json` accanto; solleva ContractError se il formato non torna.

    Gli array a oggetti richiedono allow_pickle: si leggono solo file dell'archivio fidato.
    """
    npz_path = Path(npz_path)
    json_path = npz_path.with_suffix(".json")
    if not json_path.is_file():
        _fail(json_path, "file dei metadati mancante")
    meta = json.loads(json_path.read_text(encoding="utf-8"))

    feature_names = meta.get("feature_names")
    if not isinstance(feature_names, list):
        _fail(json_path, "feature_names mancante")
    missing_cols = [c for c in HISTORY_COLUMNS if c not in feature_names]
    if missing_cols:
        _fail(json_path, f"feature_names senza le colonne storiche degli indici {missing_cols}")
    if meta.get("target_names") != TARGET_NAMES:
        _fail(json_path, f"target_names {meta.get('target_names')}, attesi {TARGET_NAMES} in quest'ordine")

    with np.load(npz_path, allow_pickle=True) as data:
        absent = [k for k in REQUIRED_KEYS if k not in data.files]
        if absent:
            _fail(npz_path, f"chiavi mancanti {absent}")
        arrays = {k: data[k] for k in REQUIRED_KEYS}

    target, target_mask = arrays["target"], arrays["target_mask"]
    n = target.shape[0] if target.ndim else 0
    if target.shape != (n, N_STEPS, len(INDICES)):
        _fail(npz_path, f"target: shape {target.shape}, attesa (N, {N_STEPS}, {len(INDICES)})")
    if target_mask.shape != target.shape or target_mask.dtype != bool:
        _fail(npz_path, f"target_mask: shape {target_mask.shape} dtype {target_mask.dtype}, attesa {target.shape} bool")
    if arrays["target_timestamps"].shape != (n, N_STEPS):
        _fail(npz_path, f"target_timestamps: shape {arrays['target_timestamps'].shape}, attesa ({n}, {N_STEPS})")
    for key in ("history", "history_mask", "history_timestamps"):
        if len(arrays[key]) != n:
            _fail(npz_path, f"{key}: {len(arrays[key])} finestre, target ne ha {n}")
    for i in range(n):
        h, hm = np.asarray(arrays["history"][i]), np.asarray(arrays["history_mask"][i])
        if h.ndim != 2 or h.shape[1] != len(feature_names) or hm.shape != h.shape:
            _fail(npz_path, f"finestra {i}: history {h.shape} / history_mask {hm.shape}, "
                            f"attese T×{len(feature_names)} uguali")

    return Area(
        name=npz_path.stem,
        feature_names=list(feature_names),
        history=arrays["history"],
        history_mask=arrays["history_mask"],
        history_timestamps=arrays["history_timestamps"],
        target=target,
        target_mask=target_mask,
        target_timestamps=arrays["target_timestamps"],
    )


def read_split(folder: str | Path) -> list[Area]:
    """Tutte le aree di una cartella, in ordine di nome; `scaler.json` non è un'area."""
    return [read_area(p) for p in sorted(Path(folder).glob("*.npz"), key=lambda p: p.stem)]


def _days(timestamps) -> np.ndarray:
    return np.array([str(t)[:10] for t in timestamps], dtype="datetime64[D]")


def _last_observation_days(area: Area) -> np.ndarray:
    """(N,) ultimo giorno di storia con tutti e tre gli indici osservati (Architettura §2.1).

    Se un giorno così non c'è, vale l'ultimo con almeno un indice; senza osservazioni, l'ultimo di storia.
    """
    cols = [area.feature_names.index(c) for c in HISTORY_COLUMNS]
    last = []
    for history, mask, days in zip(area.history, area.history_mask, area.history_timestamps, strict=True):
        values = np.asarray(history, dtype=np.float32)[:, cols]
        observed = ~np.asarray(mask, dtype=bool)[:, cols] & np.isfinite(values)
        rows = np.flatnonzero(observed.all(axis=1))
        if not rows.size:
            rows = np.flatnonzero(observed.any(axis=1))
        last.append(days[rows[-1] if rows.size else -1])
    return _days(last)


def targets_table(area: Area, split: str) -> pd.DataFrame:
    """Una riga per (finestra, query, indice) con le colonne TARGET_COLUMNS, in scala grezza.

    y_valid è falso dove target_mask è vero o il target non è finito; lì y_raw è NaN.
    horizon_days conta i giorni dall'ultima osservazione degli indici alla data del target.
    last_raw è la persistenza ufficiale (ultimo valore valido nella storia grezza).
    """
    n = area.target.shape[0]
    shape = (n, N_STEPS, len(INDICES))
    target = area.target.astype(np.float64)
    valid = ~area.target_mask & np.isfinite(target)

    target_days = _days(area.target_timestamps.reshape(-1)).reshape(n, N_STEPS)
    horizon = (target_days - _last_observation_days(area)[:, None]).astype(int)
    last = last_observation(area.history, area.history_mask, area.feature_names).astype(np.float64)

    ids = np.array(sample_ids(area, split), dtype=object)
    return pd.DataFrame({
        "sample_id": np.broadcast_to(ids[:, None, None], shape).reshape(-1),
        "query": np.broadcast_to(np.arange(N_STEPS)[None, :, None], shape).reshape(-1),
        "index": np.broadcast_to(np.array(INDICES, dtype=object)[None, None, :], shape).reshape(-1),
        "target_date": np.broadcast_to(target_days.astype(str)[:, :, None], shape).reshape(-1),
        "horizon_days": np.broadcast_to(horizon[:, :, None], shape).reshape(-1),
        "y_raw": np.where(valid, target, np.nan).reshape(-1),
        "y_valid": valid.reshape(-1),
        "last_raw": np.broadcast_to(last[:, None, :], shape).reshape(-1),
    }, columns=list(TARGET_COLUMNS))


def area_naive(area: Area, split: str) -> pd.DataFrame:
    """Persistenza ufficiale di ogni finestra dell'area, per official_metrics."""
    return naive_from_arrays(area.history, area.history_mask, area.feature_names, sample_ids(area, split))


def evaluate_split(
    predictions: pd.DataFrame, areas: Sequence[Area], split: str, threshold: float | None = 1.0
) -> dict[str, dict]:
    """Metriche ufficiali di una run su uno split: {indice: dizionario di metrics()}.

    Le predizioni devono coprire tutte e sole le finestre delle aree.
    """
    naive = pd.concat([area_naive(a, split) for a in areas])
    expected, got = set(naive.index), set(predictions["sample_id"])
    missing, extra = sorted(expected - got), sorted(got - expected)
    if missing or extra:
        raise ContractError(
            f"predizioni e finestre dello split {split!r} non coincidono: "
            f"mancano {missing[:5]}{' ...' if len(missing) > 5 else ''}, "
            f"in più {extra[:5]}{' ...' if len(extra) > 5 else ''}"
        )
    return official_metrics(predictions, naive, threshold=threshold)
