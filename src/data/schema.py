"""Lettura e controllo delle finestre di addestramento.

`read_windows` estende `src.evaluate.read_area` con il futuro: meteo perturbato, date e posizioni dei
target. `future_noise` non si legge mai: permetterebbe di ricostruire il meteo vero.

`flatten` mette in fila i giorni di tutte le finestre di un'area, storia seguita dal futuro, così
controlli e preprocessing lavorano su array e non finestra per finestra. Gli indici futuri vengono
cancellati qui, anche se un file li contenesse.

`window_errors` contiene le regole che ogni finestra deve rispettare. Le usano sia
l'audit sia il dataset: una finestra irregolare si segnala, non si corregge.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.contracts import ContractError
from src.data.scaling import FIT_SPLIT, WEATHER_FEATURES
from src.evaluate import HISTORY_COLUMNS, Area, read_area
from src.metrics_wrapper import N_STEPS

TRAIN_FOLDER = "train_multi_output_clear_sky"
TRAIN_SPLIT = FIT_SPLIT  # primo pezzo di ogni sample_id: "train/<area>/<riga>"
N_OBSERVATIONS = 3

CLOUD_FEATURES = ("thick_clouds", "thin_clouds", "clouds_shadows")
FOURIER_FEATURES = tuple(f"day_of_year_fourier_{f}_{k}" for k in (1, 2, 3) for f in ("sin", "cos"))
FEATURE_NAMES = (*WEATHER_FEATURES, *CLOUD_FEATURES, "day_of_year", *FOURIER_FEATURES, *HISTORY_COLUMNS)
WEATHER, FOURIER, VEGETATION = slice(0, 8), slice(12, 18), slice(18, 21)

_FUTURE_KEYS = ("future", "future_mask", "future_timestamps", "future_target_positions")


@dataclass(frozen=True)
class WindowArea(Area):
    """Un'area con anche il futuro; si può passare dove serve una `Area` (scaler, targets_table)."""

    future: np.ndarray  # (N,) oggetti, ciascuno T×F float32, meteo perturbato come fornito
    future_mask: np.ndarray  # (N,) oggetti, ciascuno T×F bool, True = mancante
    future_timestamps: np.ndarray  # (N,) oggetti, liste di T date ISO
    target_positions: np.ndarray  # (N, 3) int, righe di `future` in cui cadono i target


def read_windows(npz_path: str | Path) -> WindowArea:
    """Legge un'area con il futuro; solleva ContractError se il formato non torna."""
    npz_path = Path(npz_path)
    area = read_area(npz_path)
    if tuple(area.feature_names) != FEATURE_NAMES:
        raise ContractError(f"{npz_path.name}: feature_names diversi dalle 21 colonne attese, o in altro ordine")
    with np.load(npz_path, allow_pickle=True) as data:
        absent = [k for k in _FUTURE_KEYS if k not in data.files]
        if absent:
            raise ContractError(f"{npz_path.name}: chiavi mancanti {absent}")
        future, mask, timestamps, positions = (data[k] for k in _FUTURE_KEYS)

    n = area.target.shape[0]
    if positions.shape != (n, N_STEPS) or not np.issubdtype(positions.dtype, np.integer):
        raise ContractError(f"{npz_path.name}: future_target_positions {positions.shape} {positions.dtype}, "
                            f"attese ({n}, {N_STEPS}) intere")
    for name, values, masks, dates in (("history", area.history, area.history_mask, area.history_timestamps),
                                       ("future", future, mask, timestamps)):
        if not len(values) == len(masks) == len(dates) == n:
            raise ContractError(f"{npz_path.name}: {name} con un numero di finestre diverso da target ({n})")
        for i in range(n):
            expected = (len(dates[i]), len(FEATURE_NAMES))
            if not np.shape(values[i]) == np.shape(masks[i]) == expected:
                raise ContractError(f"{npz_path.name}: finestra {i}, {name} {np.shape(values[i])} e maschera "
                                    f"{np.shape(masks[i])}, attese {expected}")
    return WindowArea(**vars(area), future=future, future_mask=mask, future_timestamps=timestamps,
                      target_positions=positions)


def to_days(timestamps) -> np.ndarray:
    """Date ISO -> datetime64[D], stessa forma."""
    flat = np.array([str(t)[:10] for t in np.asarray(timestamps, dtype=object).reshape(-1)], dtype="datetime64[D]")
    return flat.reshape(np.shape(timestamps))


@dataclass(frozen=True)
class Windows:
    """N finestre in fila: i giorni della finestra i sono le righe start[i]:start[i + 1]."""

    ids: list[str]
    start: np.ndarray  # (N + 1,)
    history_len: np.ndarray  # (N,)
    days: np.ndarray  # (D,) datetime64[D]
    values: np.ndarray  # (D, 21) grezzi, NaN dove mancano
    missing: np.ndarray  # (D, 21) maschera originale oppure valore non finito
    is_future: np.ndarray  # (D,) bool
    window: np.ndarray  # (D,) numero della finestra di ogni giorno
    query: np.ndarray  # (N, 3) posizioni dei target nella finestra (history_len + posizione nel futuro)
    target_days: np.ndarray  # (N, 3) datetime64[D]
    target: np.ndarray  # (N, 3, 3) grezzi, NaN dove mancano

    @property
    def length(self) -> np.ndarray:
        return np.diff(self.start)

    @property
    def first_day(self) -> np.ndarray:
        return self.days[self.start[:-1]]

    @property
    def last_day(self) -> np.ndarray:
        return self.days[self.start[1:] - 1]

    @property
    def observed(self) -> np.ndarray:
        """(D,) giorni di storia con tutti e tre gli indici."""
        return ~self.missing[:, VEGETATION].any(axis=1)


def flatten(area: WindowArea, rows: Sequence[int] | None = None, split: str = TRAIN_SPLIT) -> Windows:
    """Le finestre `rows` (default: tutte) di un'area, storia + futuro in fila."""
    rows = range(area.target.shape[0]) if rows is None else [int(r) for r in rows]
    if not len(rows):
        raise ValueError(f"{area.name}: nessuna finestra richiesta")
    history_len = np.array([len(area.history[r]) for r in rows])
    future_len = np.array([len(area.future[r]) for r in rows])
    start = np.concatenate([[0], np.cumsum(history_len + future_len)])
    window = np.repeat(np.arange(len(rows)), history_len + future_len)
    is_future = np.arange(start[-1]) - start[window] >= history_len[window]

    values = np.concatenate([x for r in rows for x in (area.history[r], area.future[r])]).astype(np.float32)
    masks = np.concatenate([x for r in rows for x in (area.history_mask[r], area.future_mask[r])]).astype(bool)
    missing = masks | ~np.isfinite(values)
    missing[is_future, VEGETATION] = True
    values[missing] = np.nan

    picked = list(rows)
    target = area.target[picked].astype(np.float32)
    return Windows(
        ids=[f"{split}/{area.name}/{r}" for r in rows],
        start=start,
        history_len=history_len,
        days=to_days([t for r in rows for t in (*area.history_timestamps[r], *area.future_timestamps[r])]),
        values=values,
        missing=missing,
        is_future=is_future,
        window=window,
        query=history_len[:, None] + area.target_positions[picked],
        target_days=to_days(area.target_timestamps[picked]),
        target=np.where(area.target_mask[picked], np.nan, target),
    )


def window_errors(w: Windows) -> dict[str, list[str]]:
    """Regola violata -> sample_id delle finestre; vuoto se è tutto regolare."""
    n = len(w.ids)

    def windows_with(bad_day: np.ndarray, window: np.ndarray) -> np.ndarray:
        return np.bincount(window[bad_day], minlength=n) > 0

    same_window = w.window[1:] == w.window[:-1]
    gap = same_window & (np.diff(w.days).astype(int) != 1)

    length = w.length
    inside = (w.query >= w.history_len[:, None]) & (w.query < length[:, None])
    ordered = (np.diff(w.query, axis=1) > 0).all(axis=1)
    at_query = w.days[w.start[:-1, None] + np.clip(w.query, 0, length[:, None] - 1)]

    partial = w.missing[:, VEGETATION].any(axis=1) & ~w.missing[:, VEGETATION].all(axis=1)
    checks = {
        "storia o futuro vuoti": (w.history_len == 0) | (length == w.history_len),
        "giorni non consecutivi fra storia e futuro": windows_with(gap, w.window[1:]),
        "osservazioni storiche complete diverse da 3":
            np.bincount(w.window[w.observed], minlength=n) != N_OBSERVATIONS,
        "giorni di storia con solo alcuni dei tre indici": windows_with(partial, w.window),
        "posizioni dei target fuori dal futuro o non crescenti": ~(inside.all(axis=1) & ordered),
        "date dei target diverse da quelle del futuro": inside.all(axis=1) & (at_query != w.target_days).any(axis=1),
        "calendario di Fourier mancante": windows_with(w.missing[:, FOURIER].any(axis=1), w.window),
    }
    return {rule: [w.ids[i] for i in np.flatnonzero(bad)] for rule, bad in checks.items() if bad.any()}


def check_windows(w: Windows) -> None:
    errors = window_errors(w)
    if errors:
        text = "; ".join(f"{rule}: {len(ids)}, ad es. {ids[:3]}" for rule, ids in errors.items())
        raise ContractError(f"finestre irregolari: {text}")


def train_files(data_root: str | Path) -> list[Path]:
    """I file .npz del train in ordine di area. `scaler.json` non è un'area e non si legge."""
    folder = Path(data_root) / TRAIN_FOLDER
    files = sorted(folder.glob("*.npz"), key=lambda p: p.stem)
    if not files:
        raise FileNotFoundError(f"{folder}: nessun file .npz")
    return files


def read_tile_list(path: str | Path) -> list[str]:
    """Lista dei tile dei docenti: uno per riga, righe con # ignorate."""
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    tiles = [line for line in lines if line and not line.startswith("#")]
    if len(set(tiles)) != len(tiles) or not tiles:
        raise ContractError(f"{Path(path).name}: lista dei tile vuota o con ripetizioni")
    return tiles
