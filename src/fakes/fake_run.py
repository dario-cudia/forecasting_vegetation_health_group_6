"""F-MODEL.2: cartella di una run finta (owner C), MAI nei risultati.

Scrive una run con la stessa struttura di una run vera (Esperimenti §8, Roadmap §9):

    run_manifest.json        campi minimi + `synthetic: true`
    config.yaml              config risolta (data.source=synthetic, model.name=dummy_persistence)
    epochs.csv               log per epoca
    predictions/<split>.csv  tabella delle predizioni del contratto, una per split di validazione
    metrics.json             metriche ufficiali (src/metrics.py via wrapper) per split e indice

Dati generati da un RNG con seed, mai copiati dai dati reali. Le predizioni vengono da
`DummyPersistence` (q50 = last, ±0,05), i target da last + rumore che cresce con l'anticipo,
con circa il 10% di target mancanti. Serve a sviluppare report (C) e controlli di hash e
repliche (A) prima delle run vere.

Rigenerare la fixture:  python -m src.fakes.fake_run tests/fixtures/fake_run
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import config_hash, load_config, save_resolved
from src.contracts import INDICES, PREDICTION_COLUMNS, check_predictions
from src.fakes.models import DummyPersistence
from src.metrics_wrapper import official_metrics, selection_metric

SPLITS = ("val_spatial", "val_temporal")
# Aree finte: tile per la validazione spaziale, una cella di latitudine come nel test nascosto.
_AREAS = {"val_spatial": ("90ZZA", "90ZZB"), "val_temporal": ("90ZZC", "45.25")}
N_WINDOWS = 6  # finestre per area
N_QUERIES = 3
N_EPOCHS = 5
MISSING_RATE = 0.1

MANIFEST_FIELDS = (
    "experiment_id", "reference_id", "run_id", "seed", "status", "phase", "commit", "data_hash",
    "split_hash", "fit_ids_hash", "scaler_hash", "config_hash", "metric_version", "model_params", "best_epoch",
    "wall_time_s", "device", "peak_memory_if_available", "val_spatial_pinball",
    "val_temporal_pinball", "val_spatial_rmse_by_index", "val_temporal_rmse_by_index",
    "coverage", "width", "notes", "synthetic",
)
_METRICS_SCRIPT = Path(__file__).resolve().parents[1] / "metrics.py"


def _fake_predictions(split: str, rng: np.random.Generator, model: DummyPersistence, run_id: str) -> pd.DataFrame:
    rows = []
    for area in _AREAS[split]:
        for r in range(N_WINDOWS):
            sample_id = f"{split}/{area}/{r}"
            origin = date(2019, 6, 1) + timedelta(days=int(rng.integers(0, 365)))
            horizons = np.sort(rng.choice(np.arange(1, 61), size=N_QUERIES, replace=False))
            last_raw = rng.uniform(0.2, 0.7, size=len(INDICES))
            # Scala standardizzata = scala raw (come con IdentityScaler): il fake lavora in raw.
            last = torch.tensor(last_raw, dtype=torch.float64)[None]
            query_idx = torch.tensor(horizons, dtype=torch.long)[None]
            with torch.no_grad():
                pred = model(None, last, None, None, query_idx, query_idx)[0].numpy()  # R×3×3
            for q, h in enumerate(horizons):
                noise = rng.normal(0.0, 0.03 * math.sqrt(h / 10), size=len(INDICES))
                valid = rng.random(len(INDICES)) >= MISSING_RATE
                for k, name in enumerate(INDICES):
                    rows.append({
                        "run_id": run_id,
                        "sample_id": sample_id,
                        "query": q,
                        "index": name,
                        "target_date": (origin + timedelta(days=int(h))).isoformat(),
                        "horizon_days": int(h),
                        "q10": pred[q, k, 0], "q50": pred[q, k, 1], "q90": pred[q, k, 2],
                        "y_raw": last_raw[k] + noise[k] if valid[k] else np.nan,
                        "y_valid": bool(valid[k]),
                        "last_raw": last_raw[k],
                    })
    table = pd.DataFrame(rows, columns=list(PREDICTION_COLUMNS))
    check_predictions(table)
    return table


def _naive_of(table: pd.DataFrame) -> pd.DataFrame:
    wide = table.pivot_table(index="sample_id", columns="index", values="last_raw", aggfunc="first")
    return wide[list(INDICES)]


def _json_safe(value):
    """NaN e inf non sono JSON valido: diventano null (valore non misurato, Esperimenti §8)."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, data) -> None:
    # newline="\n": su Windows write_text scriverebbe CRLF e la fixture (LF in git) non coinciderebbe.
    path.write_text(json.dumps(_json_safe(data), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def write_fake_run(out_dir: str | Path, seed: int = 0) -> Path:
    """Scrive una run finta completa in `out_dir` e restituisce il percorso."""
    out = Path(out_dir)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    run_id = f"fake_run_seed{seed}"
    model = DummyPersistence()

    metrics: dict[str, dict] = {}
    for split in SPLITS:
        path = out / "predictions" / f"{split}.csv"
        _fake_predictions(split, rng, model, run_id).to_csv(path, index=False, lineterminator="\n")
        # Metriche calcolate sulla tabella riletta, così coincidono con chi legge il CSV.
        table = pd.read_csv(path, dtype={"sample_id": str})
        per_index = official_metrics(table, _naive_of(table))
        metrics[split] = {**per_index, "selection_metric": selection_metric(per_index)}
    _write_json(out / "metrics.json", metrics)

    val = metrics["val_spatial"]["selection_metric"]
    decay = np.linspace(2.0, 1.0, N_EPOCHS)
    epochs = pd.DataFrame({
        "epoch": np.arange(1, N_EPOCHS + 1),
        "train_pinball": np.round(val * decay * 0.9, 10),
        "val_spatial_pinball": np.round(val * decay, 10),
    })
    epochs.to_csv(out / "epochs.csv", index=False, lineterminator="\n")

    cfg = load_config(overrides=["data.source=synthetic", "model.name=dummy_persistence", f"train.seed={seed}"])
    save_resolved(cfg, out / "config.yaml")

    def by_index(split: str, key: str) -> dict[str, float]:
        return {name: metrics[split][name][key] for name in INDICES}

    manifest = {
        "experiment_id": "F-MODEL.2",
        "reference_id": None,
        "run_id": run_id,
        "seed": seed,
        "status": "completed",
        "phase": "tuning",
        "commit": "fake",
        "data_hash": "fake",
        "split_hash": "fake",
        "fit_ids_hash": "fake",
        "scaler_hash": "fake",
        "config_hash": config_hash(cfg),
        "metric_version": hashlib.sha256(_METRICS_SCRIPT.read_bytes()).hexdigest(),
        "model_params": sum(p.numel() for p in model.parameters()),
        "best_epoch": int(epochs.loc[epochs["val_spatial_pinball"].idxmin(), "epoch"]),
        "wall_time_s": None,
        "device": "cpu",
        "peak_memory_if_available": None,
        "val_spatial_pinball": metrics["val_spatial"]["selection_metric"],
        "val_temporal_pinball": metrics["val_temporal"]["selection_metric"],
        "val_spatial_rmse_by_index": by_index("val_spatial", "rmse"),
        "val_temporal_rmse_by_index": by_index("val_temporal", "rmse"),
        "coverage": {s: by_index(s, "coverage") for s in SPLITS},
        "width": {s: by_index(s, "interval_width") for s in SPLITS},
        "notes": "Run finta F-MODEL.2 generata da src/fakes/fake_run.py: mai nei risultati.",
        "synthetic": True,
    }
    _write_json(out / "run_manifest.json", manifest)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("uso: python -m src.fakes.fake_run CARTELLA_DI_USCITA")
    print(write_fake_run(sys.argv[1]))
