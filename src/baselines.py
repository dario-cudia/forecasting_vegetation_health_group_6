"""Baseline E0a (persistenza probabilistica) ed E0b (LightGBM a quantili), owner C.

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

E0b (Esperimenti §4): 9 regressori LightGBM, uno per indice e quantile, condivisi fra i tre passi (il
numero del passo non è una feature). Target in scala grezza. Il numero di alberi viene dall'early
stopping sulla validazione spaziale; nel refit finale è fissato prima. I regressori sono indipendenti
e i quantili si possono incrociare: si riordinano, e la frequenza degli incroci prima del riordino si
restituisce con le predizioni.

Il file salvato di entrambe registra lo split e l'hash delle finestre di fit: al caricamento un modello del
tuning non può passare per quello del refit, che usa lo stesso splits.json.

Entrambe lavorano sulla tabella TARGET_COLUMNS di `src.evaluate.targets_table`, in scala grezza. E0b
vuole anche le feature: un DataFrame con indice (sample_id, query) e una colonna per aggregato causale
(136, di A), senza NaN.
"""
from __future__ import annotations

import json
import warnings
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import INDICES, PREDICTION_COLUMNS, QUANTILES, ContractError, check_predictions
from src.files import hash_ids, write_json
from src.metrics_wrapper import N_STEPS

QUANTILE_METHOD = "linear"  # default di np.quantile

QUANTILE_COLUMNS = ("q10", "q50", "q90")
FEATURE_KEY = ["sample_id", "query"]
FIT_SPLIT = "train"  # unico split da cui vengono fit e validazione interna
E0A_FORMAT_VERSION = 2  # 2: aggiunti i quantili dei target e fit_ids_hash
E0B_FORMAT_VERSION = 2  # 2: aggiunto fit_ids_hash
E0B_PATIENCE = 30
E0B_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
}


class PersistenceBaseline:
    name = "e0a_persistence"

    def __init__(self) -> None:
        self._cells: list[dict] | None = None
        self._fit_ids_hash = ""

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
        self._cells, self._fit_ids_hash = cells, hash_ids(targets["sample_id"])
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
            "fit_ids_hash": self._fit_ids_hash,
            "cells": [dict(c) for c in self._cells],
            "n_clipped_lower": sum(c["residual_q10"] > 0 for c in self._cells),
            "n_clipped_upper": sum(c["residual_q90"] < 0 for c in self._cells),
        }

    def save(self, path: str | Path, *, split_hash: str) -> Path:
        return write_json(path, {"format_version": E0A_FORMAT_VERSION, "split_hash": split_hash, "state": self.state()})

    @classmethod
    def load(cls, path: str | Path, *, split_hash: str, fit_ids_hash: str) -> PersistenceBaseline:
        """Rilegge gli offset e verifica split e finestre di fit (`src.files.hash_ids`)."""
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        state = data.get("state", {})
        if data.get("format_version") != E0A_FORMAT_VERSION or state.get("model") != cls.name:
            raise ContractError(f"{path.name}: non è un modello E0a scritto da src.baselines")
        if data["split_hash"] != split_hash:
            raise ContractError(f"{path.name}: stimato sullo split {data['split_hash']}, atteso {split_hash}")
        _check_fit_windows(path, state, fit_ids_hash)
        model = cls()
        model._cells, model._fit_ids_hash = state["cells"], fit_ids_hash
        return model


def _check_fit_windows(path: Path, state: Mapping, fit_ids_hash: str) -> None:
    if state["fit_ids_hash"] != fit_ids_hash:
        raise ContractError(f"{path.name}: stimato su altre finestre di fit; modello del tuning invece del refit?")


def sort_quantiles(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, 3) quantili grezzi -> (quantili ordinati, bool per riga: c'era un incrocio)."""
    return np.sort(raw, axis=1), (np.diff(raw, axis=1) < 0).any(axis=1)


def _lightgbm():
    # Import qui e non in testa: su Mac LightGBM richiede libomp, ed E0a deve funzionare anche senza.
    import lightgbm

    return lightgbm


def _check_features(features: pd.DataFrame) -> None:
    if list(features.index.names) != FEATURE_KEY:
        raise ContractError(f"E0b: indice delle feature {list(features.index.names)}, atteso {FEATURE_KEY}")
    if features.index.has_duplicates:
        raise ContractError("E0b: righe di feature duplicate per (sample_id, query)")
    finite = np.isfinite(features.to_numpy(dtype=float)).all(axis=0)
    if not finite.all():
        raise ContractError(f"E0b: valori non finiti nelle feature {list(features.columns[~finite][:5])}")


def _rows_for(features: pd.DataFrame, targets: pd.DataFrame) -> np.ndarray:
    """Matrice delle feature nell'ordine delle righe di `targets`, abbinata per (sample_id, query)."""
    rows = features.index.get_indexer(pd.MultiIndex.from_frame(targets[FEATURE_KEY]))
    if (rows < 0).any():
        missing = targets.loc[rows < 0, FEATURE_KEY].drop_duplicates().head(5)
        raise ContractError(f"E0b: feature mancanti per {list(missing.itertuples(index=False, name=None))}")
    return features.to_numpy(dtype=float)[rows]


def _check_train_only(targets: pd.DataFrame) -> set[str]:
    ids = set(targets["sample_id"])
    foreign = sorted({s.split("/", 1)[0] for s in ids} - {FIT_SPLIT})
    if foreign:
        raise ContractError(f"E0b: finestre di split vietati {foreign}, ammesso solo {FIT_SPLIT!r}")
    return ids


class LightGBMBaseline:
    name = "e0b_lightgbm"

    def __init__(self, seed: int = 42, **params) -> None:
        """`params` sovrascrive E0B_PARAMS. Senza campionamento di righe o colonne il seed non ha effetto."""
        unknown = sorted(set(params) - set(E0B_PARAMS))
        if unknown:
            raise ValueError(f"E0b: parametri sconosciuti {unknown}, ammessi {sorted(E0B_PARAMS)}")
        self.seed = seed
        self.params = {**E0B_PARAMS, **params}
        self._boosters: dict[str, dict] | None = None  # indice -> colonna del quantile -> Booster
        self._columns: list[str] = []
        self._split_hash = ""
        self._fit_ids_hash = ""

    def fit(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        val_features: pd.DataFrame,
        val_targets: pd.DataFrame,
        *,
        split_hash: str,
    ) -> LightGBMBaseline:
        """Fit sui soli dati di fit, early stopping (metrica quantile) sulla validazione spaziale."""
        shared = sorted(_check_train_only(targets) & _check_train_only(val_targets))
        if shared:
            raise ContractError(f"E0b: finestre sia nel fit sia nella validazione {shared[:5]}")
        return self._train(features, targets, split_hash, val=(val_features, val_targets))

    def refit(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        n_trees: Mapping[str, Mapping[str, int]],
        *,
        split_hash: str,
    ) -> LightGBMBaseline:
        """Refit finale con numero di alberi fissato, nel formato di `state()["n_trees"]`."""
        _check_train_only(targets)
        return self._train(features, targets, split_hash, n_trees=n_trees)

    def _train(self, features, targets, split_hash, *, val=None, n_trees=None) -> LightGBMBaseline:
        lgb = _lightgbm()
        columns = [str(c) for c in features.columns]
        train_xy = self._by_index(features, targets, columns, "fit")
        val_xy = None if val is None else self._by_index(*val, columns, "validazione")

        boosters: dict[str, dict] = {}
        for name in INDICES:
            boosters[name] = {}
            for column, alpha in zip(QUANTILE_COLUMNS, QUANTILES, strict=True):
                params = {k: v for k, v in self.params.items() if k != "n_estimators"}
                # deterministic e force_col_wise: stesso modello a ogni esecuzione sulla stessa macchina.
                params |= {"objective": "quantile", "alpha": alpha, "metric": "quantile", "seed": self.seed,
                           "deterministic": True, "force_col_wise": True, "verbosity": -1}
                train = lgb.Dataset(*train_xy[name])
                if val_xy is None:
                    boosters[name][column] = lgb.train(params, train, int(n_trees[name][column]))
                else:
                    boosters[name][column] = lgb.train(
                        params, train, self.params["n_estimators"],
                        valid_sets=[lgb.Dataset(*val_xy[name], reference=train)],
                        callbacks=[lgb.early_stopping(E0B_PATIENCE, verbose=False)],
                    )
        self._boosters, self._columns, self._split_hash = boosters, columns, split_hash
        self._fit_ids_hash = hash_ids(targets["sample_id"])
        return self

    @staticmethod
    def _by_index(features, targets, columns, where) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Per ogni indice (X, y) dei soli target validi."""
        _check_columns(features, columns)
        _check_features(features)
        valid = targets[targets["y_valid"].astype(bool)]
        out = {}
        for name in INDICES:
            rows = valid[valid["index"] == name]
            if rows.empty:
                raise ValueError(f"E0b: nessun target valido per l'indice {name} ({where})")
            out[name] = (_rows_for(features, rows), rows["y_raw"].to_numpy(dtype=float))
        return out

    def predict(
        self, features: pd.DataFrame, targets: pd.DataFrame, run_id: str
    ) -> tuple[pd.DataFrame, dict[str, float]]:
        """(tabella delle predizioni, frequenza degli incroci prima del riordino per indice).

        Una riga per riga di `targets`, stesso ordine. `y_raw` e `y_valid` si copiano senza usarli.
        """
        boosters = self._fitted("predict")
        _check_columns(features, self._columns)
        _check_features(features)
        x = _rows_for(features, targets)
        quantiles = np.full((len(targets), 3), np.nan)
        crossing = {}
        for name in INDICES:
            sel = (targets["index"] == name).to_numpy()
            if not sel.any():
                continue
            raw = np.column_stack([boosters[name][c].predict(x[sel]) for c in QUANTILE_COLUMNS])
            quantiles[sel], crossed = sort_quantiles(raw)
            crossing[name] = float(crossed.mean())
        table = targets.assign(run_id=run_id, **dict(zip(QUANTILE_COLUMNS, quantiles.T, strict=True)))
        table = table[list(PREDICTION_COLUMNS)]
        check_predictions(table)
        return table, crossing

    def _fitted(self, method: str) -> dict[str, dict]:
        if self._boosters is None:
            raise RuntimeError(f"E0b: chiamare fit o refit prima di {method}")
        return self._boosters

    def state(self) -> dict:
        """Tutto ciò che serve a ripetere la run, da salvare nel manifest."""
        boosters = self._fitted("state")
        return {
            "model": self.name,
            "seed": self.seed,
            "params": dict(self.params),
            "patience": E0B_PATIENCE,
            "target_scale": "raw",
            "split_hash": self._split_hash,
            "fit_ids_hash": self._fit_ids_hash,
            "features": list(self._columns),
            "n_trees": {
                # best_iteration è 0 o -1 quando non c'è stato early stopping: valgono tutti gli alberi.
                name: {c: b.best_iteration if b.best_iteration > 0 else b.num_trees() for c, b in per_q.items()}
                for name, per_q in boosters.items()
            },
        }

    def save(self, path: str | Path) -> Path:
        """Un solo JSON con stato e alberi, senza quelli oltre l'early stopping."""
        boosters = self._fitted("save")
        trees = {name: {c: b.model_to_string() for c, b in per_q.items()} for name, per_q in boosters.items()}
        return write_json(path, {"format_version": E0B_FORMAT_VERSION, "state": self.state(), "trees": trees})

    @classmethod
    def load(cls, path: str | Path, *, split_hash: str, fit_ids_hash: str) -> LightGBMBaseline:
        """Rilegge il modello e verifica split e finestre di fit (`src.files.hash_ids`)."""
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        state = data.get("state", {})
        if data.get("format_version") != E0B_FORMAT_VERSION or state.get("model") != cls.name:
            raise ContractError(f"{path.name}: non è un modello E0b scritto da src.baselines")
        if state["split_hash"] != split_hash:
            raise ContractError(f"{path.name}: stimato sullo split {state['split_hash']}, atteso {split_hash}")
        _check_fit_windows(path, state, fit_ids_hash)
        lgb = _lightgbm()
        model = cls(seed=state["seed"], **state["params"])
        model._boosters = {
            name: {c: lgb.Booster(model_str=text) for c, text in per_q.items()} for name, per_q in data["trees"].items()
        }
        model._columns, model._split_hash, model._fit_ids_hash = state["features"], split_hash, fit_ids_hash
        return model


def _check_columns(features: pd.DataFrame, expected: list[str]) -> None:
    if [str(c) for c in features.columns] != expected:
        raise ContractError(f"E0b: colonne delle feature diverse da quelle del fit ({len(expected)}, stesso ordine)")
