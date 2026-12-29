"""Scrive aree finte nel formato dei file forniti (`<area>.npz` + `<area>.json`), solo per i test.

Stesse chiavi, dtype e array a lunghezza variabile dei file in DATA/ (controllati il 09/12/2026
su `ood-s_chopped_multi_output_clear_sky/45.25`). Valori generati, mai copiati dai dati reali.

Disposizione dei giorni di ogni finestra (serve a ricavare a mano i valori attesi nei test):
- storia di 21 giorni da `start` a `start + 20`; gli indici sono osservati nei giorni 0, 10 e 20,
  e il giorno 20 vale `last`;
- futuro di 30 giorni da `start + 21`; i target cadono nelle posizioni 9, 19 e 29, cioè ai
  giorni `start + 30`, `start + 40`, `start + 50`, con anticipo di 10, 20 e 30 giorni.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

FEATURE_NAMES = [
    "wind", "humidity", "solar_irradiance", "rainfall", "pressure", "avg_temperature",
    "min_temperature", "max_temperature", "thick_clouds", "thin_clouds", "clouds_shadows",
    "day_of_year", "day_of_year_fourier_sin_1", "day_of_year_fourier_cos_1",
    "day_of_year_fourier_sin_2", "day_of_year_fourier_cos_2", "day_of_year_fourier_sin_3",
    "day_of_year_fourier_cos_3", "target_history_avg_NDVI_clear_sky",
    "target_history_avg_GNDVI_clear_sky", "target_history_avg_EVI_clear_sky",
]
TARGET_NAMES = ["avg_NDVI_clear_sky", "avg_GNDVI_clear_sky", "avg_EVI_clear_sky"]
NPZ_KEYS = (
    "history", "history_mask", "history_timestamps", "future", "future_mask", "future_noise",
    "future_timestamps", "target", "target_mask", "future_target_positions", "target_timestamps", "climate",
)
HISTORY_DAYS, FUTURE_DAYS = 21, 30
OBS_DAYS = (0, 10, 20)
TARGET_POSITIONS = (9, 19, 29)
_VEG = slice(18, 21)


def _ts(day: date) -> str:
    return f"{day.isoformat()}T00:00:00.000000000"


def _objects(items: list) -> np.ndarray:
    out = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        out[i] = item
    return out


def write_area(
    folder: str | Path,
    name: str,
    target: np.ndarray,
    last: np.ndarray,
    target_mask: np.ndarray | None = None,
    start: date = date(2021, 5, 1),
    target_names: list[str] | None = None,
    drop_keys: tuple[str, ...] = (),
) -> Path:
    """Scrive `<name>.npz` e `<name>.json` in `folder`; restituisce il path del .npz.

    target (N, 3 passi, 3 indici) e last (N, 3) in scala grezza; target_mask True = mancante.
    Le finestre successive partono 7 giorni dopo la precedente.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = np.asarray(target, dtype=np.float32)
    last = np.asarray(last, dtype=np.float32)
    n = target.shape[0]
    mask = np.zeros(target.shape, dtype=bool) if target_mask is None else np.asarray(target_mask, dtype=bool)
    rng = np.random.default_rng(0)
    n_feat = len(FEATURE_NAMES)

    hist, hmask, hts, fut, fmask, fnoise, fts, tts, records = [], [], [], [], [], [], [], [], []
    for i in range(n):
        day0 = start + timedelta(days=7 * i)
        h = rng.uniform(0.0, 1.0, size=(HISTORY_DAYS, n_feat)).astype(np.float32)
        hm = np.zeros((HISTORY_DAYS, n_feat), dtype=bool)
        h[:, _VEG] = np.nan
        hm[:, _VEG] = True
        for d in OBS_DAYS:
            h[d, _VEG] = last[i] - 0.01 * (20 - d) / 10
            hm[d, _VEG] = False
        f = rng.uniform(0.0, 1.0, size=(FUTURE_DAYS, n_feat)).astype(np.float32)
        fm = np.zeros((FUTURE_DAYS, n_feat), dtype=bool)
        f[:, _VEG] = np.nan
        fm[:, _VEG] = True
        hist.append(h)
        hmask.append(hm)
        fut.append(f)
        fmask.append(fm)
        fnoise.append(rng.normal(size=(FUTURE_DAYS, n_feat)).astype(np.float32))
        hts.append([_ts(day0 + timedelta(days=d)) for d in range(HISTORY_DAYS)])
        future_days = [day0 + timedelta(days=HISTORY_DAYS + d) for d in range(FUTURE_DAYS)]
        fts.append([_ts(d) for d in future_days])
        tts.append([_ts(future_days[p]) for p in TARGET_POSITIONS])
        records.append({
            "area": name,
            "csv": f"minicube_0_{name}.csv",
            "history_start": hts[-1][0],
            "history_end": hts[-1][-1],
            "future_start": tts[-1][0],  # come nei file veri: data del primo target, non primo giorno di future
            "future_end": fts[-1][-1],
            "climate": "unknown",
        })

    target_ts = np.empty((n, 3), dtype=object)
    for i in range(n):
        target_ts[i] = tts[i]
    arrays = {
        "history": _objects(hist),
        "history_mask": _objects(hmask),
        "history_timestamps": _objects(hts),
        "future": _objects(fut),
        "future_mask": _objects(fmask),
        "future_noise": _objects(fnoise),
        "future_timestamps": _objects(fts),
        "target": target,
        "target_mask": mask,
        "future_target_positions": np.tile(np.array(TARGET_POSITIONS, dtype=np.int64), (n, 1)),
        "target_timestamps": target_ts,
        "climate": np.array(["unknown"] * n),
    }
    for key in drop_keys:
        arrays.pop(key)
    npz = folder / f"{name}.npz"
    np.savez(npz, **arrays)

    meta = {
        "area": name,
        "feature_names": FEATURE_NAMES,
        "target_names": TARGET_NAMES if target_names is None else target_names,
        "target_column": TARGET_NAMES,
        "history_window": 3,
        "forecast_window": 3,
        "step": 4,
        "noise_percentage": 0.1,
        "scaler_mode": "standardization_arcsinh",
        "min_samples_per_month": 100,
        "g5_target": 2.0,
        "metadata_records": records,
    }
    (folder / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npz
