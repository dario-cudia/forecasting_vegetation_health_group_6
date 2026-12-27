"""Baseline E0a: persistenza probabilistica (owner C). E0b (LightGBM) arriva in settimana 2.

E0a (Esperimenti §4): per ogni passo h e indice k, sui SOLI dati di fit, residui grezzi
r = y - last sui target validi; quantili empirici Q10(r) e Q90(r) con il metodo di default di
NumPy (lineare). Poi, per ogni finestra:

    q50 = last
    q10 = last + min(Q10(r), 0)
    q90 = last + max(Q90(r), 0)

Se un indice non è mai osservato nella storia, `last` manca e la persistenza non esiste: lì si usano
i quantili Q10, Q50 e Q90 dei target di fit della stessa cella, con un avviso. Le righe restano
riconoscibili nella tabella, perché `last_raw` è NaN.

Il taglio a zero tiene la mediana sulla persistenza e i quantili ordinati; quante volte scatta
si registra in `state()`. Nessun fit sulle validazioni né sui test: la scelta dei dati spetta a
chi chiama `fit`. Una sola run deterministica, uscita nel formato della tabella delle predizioni.

Lavora sulla tabella TARGET_COLUMNS di `src.evaluate.targets_table`, in scala grezza.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.contracts import INDICES, PREDICTION_COLUMNS, QUANTILES, check_predictions
from src.metrics_wrapper import N_STEPS

QUANTILE_METHOD = "linear"  # default di np.quantile


class PersistenceBaseline:
    name = "e0a_persistence"

    def __init__(self) -> None:
        self._cells: list[dict] | None = None

    def fit(self, targets: pd.DataFrame) -> PersistenceBaseline:
        """Stima offset dei residui y_raw - last_raw e quantili dei target validi, per (query, indice)."""
        valid = targets[targets["y_valid"].astype(bool)]
        residuals = valid["y_raw"].to_numpy(dtype=float) - valid["last_raw"].to_numpy(dtype=float)
        cells = []
        for q in range(N_STEPS):
            for name in INDICES:
                sel = ((valid["query"] == q) & (valid["index"] == name)).to_numpy()
                r = residuals[sel]
                r = r[np.isfinite(r)]
                if r.size == 0:
                    raise ValueError(f"E0a: nessun residuo valido per passo {q}, indice {name}")
                r10, r90 = np.quantile(r, [0.1, 0.9], method=QUANTILE_METHOD)
                y = valid["y_raw"].to_numpy(dtype=float)[sel]
                y10, y50, y90 = np.quantile(y, QUANTILES, method=QUANTILE_METHOD)
                cells.append({
                    "query": q, "index": name, "n": int(r.size),
                    "residual_q10": float(r10), "residual_q90": float(r90),
                    "lower": float(min(r10, 0.0)), "upper": float(max(r90, 0.0)),
                    "target_q10": float(y10), "target_q50": float(y50), "target_q90": float(y90),
                })
        self._cells = cells
        return self

    def _by_cell(self) -> pd.DataFrame:
        if self._cells is None:
            raise RuntimeError("E0a: chiamare fit prima di predict")
        return pd.DataFrame(self._cells).set_index(["query", "index"])

    def predict(self, targets: pd.DataFrame, run_id: str) -> pd.DataFrame:
        """Tabella delle predizioni del contratto, una riga per riga di `targets`, stesso ordine."""
        cells = self._by_cell()
        keys = pd.MultiIndex.from_arrays([targets["query"], targets["index"]])
        cells = cells.reindex(keys)
        last = targets["last_raw"].to_numpy(dtype=float)
        quantiles = {"q10": last + cells["lower"].to_numpy(), "q50": last, "q90": last + cells["upper"].to_numpy()}
        missing = ~np.isfinite(last)
        if missing.any():
            n = targets.loc[missing, "sample_id"].nunique()
            warnings.warn(f"E0a: {n} finestre con un indice mai osservato, si usano i quantili dei target di fit",
                          RuntimeWarning, stacklevel=2)
            quantiles = {q: np.where(missing, cells[f"target_{q}"].to_numpy(), v) for q, v in quantiles.items()}
        table = targets.assign(run_id=run_id, **quantiles)
        table = table[list(PREDICTION_COLUMNS)]
        check_predictions(table)
        return table

    def state(self) -> dict:
        """Parametri stimati, da salvare con la run: metodo, n e offset per cella, tagli a zero."""
        if self._cells is None:
            raise RuntimeError("E0a: chiamare fit prima di state")
        return {
            "model": self.name,
            "method": QUANTILE_METHOD,
            "quantiles": [0.1, 0.9],
            "cells": [dict(c) for c in self._cells],
            "n_clipped_lower": sum(c["residual_q10"] > 0 for c in self._cells),
            "n_clipped_upper": sum(c["residual_q90"] < 0 for c in self._cells),
        }
