"""Wrapper delle metriche ufficiali sulla tabella delle predizioni (owner C).

Le tabelle ufficiali si calcolano SOLO con `src/metrics.py`, lo script dei docenti spostato
senza modifiche (un test ne controlla l'hash). Questo modulo è codice nostro e lo avvolge:

- ricostruisce dalla tabella delle predizioni (`src/contracts.PREDICTION_COLUMNS`) gli array
  `pred (N, 3 passi, 3 indici, 3 quantili)` e `target (N, 3, 3)` con NaN dove y_valid è falso;
- calcola la persistenza con `last_observation()` sugli array grezzi `history`/`history_mask`;
- chiama `metrics()` una volta per indice.

Fonti: Esperimenti §3, Roadmap §4, protocol_decisions.md §4–5.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.contracts import INDICES, QUANTILES, ContractError, check_predictions
from src.metrics import last_observation, metrics

N_STEPS = 3  # tre acquisizioni future per finestra
LAST_RAW_TOL = 1e-6  # last_raw della tabella vs persistenza ufficiale (float32 -> float64)


def table_to_arrays(table: pd.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Tabella delle predizioni di una run -> (sample_ids, pred (N,3,3,3), target (N,3,3)).

    L'ordine delle finestre è quello di prima comparsa nella tabella. Ogni finestra deve avere
    tutte le 3 query x 3 indici; target = NaN dove y_valid è falso.
    """
    check_predictions(table)
    runs = table["run_id"].unique()
    if len(runs) != 1:
        raise ContractError(f"run_id: attesa una sola run per tabella, trovate {sorted(runs)}")

    sample_ids = list(pd.unique(table["sample_id"]))
    expected_cells = N_STEPS * len(INDICES)
    counts = table.groupby("sample_id", sort=False).size()
    incomplete = counts[counts != expected_cells]
    bad_query = table.loc[~table["query"].isin(range(N_STEPS)), "sample_id"].unique()
    if len(incomplete) or len(bad_query):
        bad = sorted(set(incomplete.index) | set(bad_query))
        raise ContractError(
            f"finestre senza tutte le {N_STEPS} query x {len(INDICES)} indici: {bad[:5]}"
            + (" ..." if len(bad) > 5 else "")
        )

    s = table["sample_id"].map({sid: i for i, sid in enumerate(sample_ids)}).to_numpy()
    q = table["query"].to_numpy(dtype=int)
    k = table["index"].map({name: i for i, name in enumerate(INDICES)}).to_numpy()

    pred = np.full((len(sample_ids), N_STEPS, len(INDICES), 3), np.nan)
    pred[s, q, k] = table[["q10", "q50", "q90"]].to_numpy(dtype=float)
    target = np.full((len(sample_ids), N_STEPS, len(INDICES)), np.nan)
    valid = table["y_valid"].astype(bool).to_numpy()
    target[s[valid], q[valid], k[valid]] = table["y_raw"].to_numpy(dtype=float)[valid]
    return sample_ids, pred, target


def naive_from_arrays(
    histories: Sequence[np.ndarray],
    history_masks: Sequence[np.ndarray],
    feature_names: Sequence[str],
    sample_ids: Sequence[str],
) -> pd.DataFrame:
    """Persistenza ufficiale: ultimo valore valido di ogni indice nella storia grezza.

    `histories` e `history_masks` sono gli array `history`/`history_mask` di un .npz (mai
    tensori normalizzati o riempiti), `feature_names` viene dal .json corrispondente.
    Restituisce un DataFrame indicizzato per sample_id con colonne NDVI, GNDVI, EVI.
    """
    if len(sample_ids) != len(histories):
        raise ValueError(f"sample_id: {len(sample_ids)} identificativi per {len(histories)} finestre")
    values = last_observation(histories, history_masks, list(feature_names))
    return pd.DataFrame(values, index=pd.Index(list(sample_ids), name="sample_id"), columns=list(INDICES))


def _check_last_raw(table: pd.DataFrame, naive: pd.DataFrame, sample_ids: list[str]) -> None:
    """Il last_raw della tabella deve coincidere con la persistenza calcolata sui dati grezzi."""
    missing = [sid for sid in sample_ids if sid not in naive.index]
    if missing:
        raise ContractError(f"persistenza mancante per le finestre {missing[:5]}" + (" ..." if len(missing) > 5 else ""))
    expected = naive.loc[table["sample_id"]].to_numpy(dtype=float)
    k = table["index"].map({name: i for i, name in enumerate(INDICES)}).to_numpy()
    expected = expected[np.arange(len(table)), k]
    got = table["last_raw"].to_numpy(dtype=float)
    if not np.isclose(got, expected, rtol=0.0, atol=LAST_RAW_TOL, equal_nan=True).all():
        raise ContractError(
            "last_raw: diverso dalla persistenza ufficiale (last_observation sugli array grezzi); "
            "è stato calcolato su dati normalizzati o riempiti?"
        )


def official_metrics(table: pd.DataFrame, naive: pd.DataFrame, threshold: float | None = 1.0) -> dict[str, dict]:
    """Metriche ufficiali di una run su uno split: {indice: dizionario di metrics()}.

    `naive` è la persistenza di naive_from_arrays (indice sample_id, colonne NDVI/GNDVI/EVI).
    `threshold` esclude gli item con |target| > threshold, come lo script ufficiale.
    """
    sample_ids, pred, target = table_to_arrays(table)
    _check_last_raw(table, naive, sample_ids)
    naive_arr = naive.loc[sample_ids, list(INDICES)].to_numpy(dtype=np.float32)
    return {
        name: metrics(pred[:, :, k, :], target[:, :, k], naive_arr[:, k], quantiles=list(QUANTILES), threshold=threshold)
        for k, name in enumerate(INDICES)
    }


def selection_metric(results: dict[str, dict]) -> float:
    """Metrica di selezione dei checkpoint: media sui 3 indici della pinball_loss ufficiale."""
    return float(np.mean([results[name]["pinball_loss"] for name in INDICES]))
