"""F-EVAL.2: predizioni finte di 5 seed più calibrazione.

Per ogni seed 42–46 scrive `seed<N>/val_spatial.csv` e `seed<N>/calibration.csv` nel formato della tabella
delle predizioni. Le finestre sono le stesse per tutti i seed: 9 tile finti per tabella, come nello split.

Proprietà note, utili per provare ensemble, CQR e bootstrap per tile:
- q50 = valore senza rumore + errore del seed: la media dei seed sbaglia meno di ognuno;
- l'intervallo è stretto apposta (±0,6 deviazioni standard, copertura intorno al 50%): la CQR deve allargarlo;
- ogni tile ha un proprio livello di rumore: il bootstrap per tile è più largo di quello per finestra.

Rigenerare la fixture:  python -m src.fakes.fake_predictions tests/fixtures/fake_predictions
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import INDICES, PREDICTION_COLUMNS, check_predictions

SEEDS = (42, 43, 44, 45, 46)
TILES = {"val_spatial": [f"90ZA{c}" for c in "ABCDEFGHJ"], "calibration": [f"91ZB{c}" for c in "ABCDEFGHJ"]}
WINDOWS_PER_TILE = 4
HORIZONS = (5, 10, 20)
SEED_ERROR, HALF_WIDTH = 0.02, 0.6
_DECIMALS = 5


def _truth(subset: str) -> pd.DataFrame:
    """Finestre, target e valore senza rumore, uguali per tutti i seed."""
    rng = np.random.default_rng(list(TILES).index(subset))
    rows = []
    for tile in TILES[subset]:
        tile_noise = rng.uniform(0.02, 0.10)
        for row in range(WINDOWS_PER_TILE):
            origin = date(2019, 4, 1) + timedelta(days=int(rng.integers(0, 150)))
            last = rng.uniform(0.3, 0.7, size=len(INDICES))
            trend = rng.normal(0.0, 0.05)
            for query, horizon in enumerate(HORIZONS):
                sigma = tile_noise * (horizon / HORIZONS[-1]) ** 0.5
                for k, name in enumerate(INDICES):
                    signal = last[k] + trend * horizon / HORIZONS[-1]
                    rows.append({
                        "sample_id": f"train/{tile}/{row}", "query": query, "index": name,
                        "target_date": (origin + timedelta(days=horizon)).isoformat(), "horizon_days": horizon,
                        "y_raw": signal + rng.normal(0.0, sigma), "y_valid": True, "last_raw": last[k],
                        "signal": signal, "sigma": sigma,
                    })
    return pd.DataFrame(rows)


def fake_predictions(subset: str, seed: int) -> pd.DataFrame:
    truth = _truth(subset)
    rng = np.random.default_rng([seed, list(TILES).index(subset)])
    q50 = truth["signal"] + rng.normal(0.0, SEED_ERROR, size=len(truth))
    half = HALF_WIDTH * truth["sigma"]
    table = truth.assign(run_id=f"fake_predictions_seed{seed}", q10=q50 - half, q50=q50, q90=q50 + half)
    table = table[list(PREDICTION_COLUMNS)].round(_DECIMALS)
    check_predictions(table)
    return table


def write_fake_predictions(out_dir: str | Path) -> Path:
    out = Path(out_dir)
    for seed in SEEDS:
        folder = out / f"seed{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        for subset in TILES:
            fake_predictions(subset, seed).to_csv(folder / f"{subset}.csv", index=False, lineterminator="\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("uso: python -m src.fakes.fake_predictions CARTELLA")
    print(write_fake_predictions(sys.argv[1]))
