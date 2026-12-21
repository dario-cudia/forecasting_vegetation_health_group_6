"""Contratto comune fra dati (A), modelli (B) e valutazione (C).

BOZZA: da approvare in riunione. Se A o B cambiano qualcosa, si modifica qui e in
tests/test_contracts.py.

Fonti: Architettura §2.4 (chiavi e shape del batch), Divisione del lavoro §2 (contratto),
Roadmap §1.2. Fake e moduli reali devono passare gli stessi controlli.
"""
from __future__ import annotations

from typing import Protocol, TypedDict, runtime_checkable

import numpy as np
import pandas as pd
import torch

INDICES = ("NDVI", "GNDVI", "EVI")
QUANTILES = (0.1, 0.5, 0.9)

N_VEG = 18  # 9 indici storici standardizzati, 3 età/30, 6 pendenze per 30 giorni
N_WX = 23  # 8 meteo, 6 Fourier, 8 flag di mancanza, 1 flag is_future
WX_METEO = slice(0, 8)
WX_FOURIER = slice(8, 14)
WX_MISSING = slice(14, 22)
WX_IS_FUTURE = 22


class ContractError(ValueError):
    """Un batch, una predizione o una tabella non rispetta il contratto."""


class Batch(TypedDict):
    veg: torch.Tensor  # B×18  float32
    last: torch.Tensor  # B×3   float32, scala dei target standardizzati
    wx: torch.Tensor  # B×L×23 float32, padding in coda
    wx_valid: torch.Tensor  # B×L   bool, False sul padding
    history_len: torch.Tensor  # B     long, solo indexing e controlli, mai feature
    future_len: torch.Tensor  # B     long, solo indexing e controlli, mai feature
    query_idx: torch.Tensor  # B×R   long, giorni futuri reali, strettamente crescenti
    horizon_days: torch.Tensor  # B×R   long, giorni interi > 0 dall'ultima osservazione
    y: torch.Tensor  # B×R×3 float32, solo supervisione; NaN ammesso dove y_valid è False
    y_valid: torch.Tensor  # B×R×3 bool
    y_raw: torch.Tensor  # B×R×3 float32, scala originale, solo valutazione
    last_raw: torch.Tensor  # B×3   float32, scala originale, solo valutazione
    sample_id: list[str]  # "split/area/riga", mai su GPU


# Chiavi che possono entrare nel forward del modello.
MODEL_INPUT_KEYS = ("veg", "last", "wx", "wx_valid", "query_idx", "horizon_days")
BATCH_KEYS = tuple(Batch.__annotations__)

_FLOAT, _BOOL, _LONG = "float", "bool", "long"
# chiave -> (shape simbolica, tipo)
_SPEC = {
    "veg": (("B", N_VEG), _FLOAT),
    "last": (("B", 3), _FLOAT),
    "wx": (("B", "L", N_WX), _FLOAT),
    "wx_valid": (("B", "L"), _BOOL),
    "history_len": (("B",), _LONG),
    "future_len": (("B",), _LONG),
    "query_idx": (("B", "R"), _LONG),
    "horizon_days": (("B", "R"), _LONG),
    "y": (("B", "R", 3), _FLOAT),
    "y_valid": (("B", "R", 3), _BOOL),
    "y_raw": (("B", "R", 3), _FLOAT),
    "last_raw": (("B", 3), _FLOAT),
}


def _check_dtype(key: str, t: torch.Tensor, kind: str) -> None:
    ok = {
        _FLOAT: t.is_floating_point(),
        _BOOL: t.dtype == torch.bool,
        _LONG: t.dtype in (torch.int64, torch.int32),
    }[kind]
    if not ok:
        raise ContractError(f"{key}: dtype {t.dtype}, atteso {kind}")


def _check_shapes(batch: dict) -> dict[str, int]:
    dims: dict[str, int] = {}
    for key, (shape, kind) in _SPEC.items():
        t = batch[key]
        if not isinstance(t, torch.Tensor):
            raise ContractError(f"{key}: atteso torch.Tensor, trovato {type(t).__name__}")
        _check_dtype(key, t, kind)
        if t.dim() != len(shape):
            raise ContractError(f"{key}: shape {tuple(t.shape)}, attesa {shape}")
        for size, sym in zip(t.shape, shape):
            if isinstance(sym, int):
                if size != sym:
                    raise ContractError(f"{key}: shape {tuple(t.shape)}, attesa {shape}")
            elif dims.setdefault(sym, size) != size:
                raise ContractError(f"{key}: dimensione {sym}={size}, altrove {dims[sym]}")
    return dims


@runtime_checkable
class QuantileModel(Protocol):
    """Interfaccia obbligatoria di ogni modello (fake, baseline neurali, AgroMixer).

    Il forward riceve solo MODEL_INPUT_KEYS; mai target, maschere dei target, metadati,
    future_noise o lunghezze totali. `encode` e `predict_at` (Architettura §3.5) sono
    facoltativi e restano fuori da questo protocollo.
    """

    def forward(self, veg, last, wx, wx_valid, query_idx, horizon_days) -> torch.Tensor:
        """Restituisce B×R×3×3: [batch, query, indice NDVI/GNDVI/EVI, quantile .1/.5/.9],
        nella scala dei target standardizzati."""
        ...


@runtime_checkable
class TargetScaler(Protocol):
    """Scaler dei target (lineare, stimato solo sul fit).

    Due inverse distinte per non sbagliare l'asse dell'indice:
    `inverse_targets` vuole l'indice sull'ultimo asse (...×3), `inverse_predictions` sul
    penultimo (...×3×Q).
    """

    def transform_targets(self, y_raw: torch.Tensor) -> torch.Tensor: ...

    def inverse_targets(self, y: torch.Tensor) -> torch.Tensor: ...

    def inverse_predictions(self, pred: torch.Tensor) -> torch.Tensor: ...


def check_model_output(pred: torch.Tensor, batch: dict) -> None:
    """Verifica l'uscita di un modello sul batch: shape B×R×3×3, finita, quantili ordinati."""
    B, R = batch["query_idx"].shape
    expected = (B, R, len(INDICES), len(QUANTILES))
    if tuple(pred.shape) != expected:
        raise ContractError(f"uscita del modello: shape {tuple(pred.shape)}, attesa {expected}")
    if not torch.isfinite(pred).all():
        raise ContractError("uscita del modello: valori non finiti")
    if (pred[..., 1:] < pred[..., :-1]).any():
        raise ContractError("uscita del modello: quantili non ordinati")


# Tabella delle predizioni: formato unico per baseline, reti, ensemble e CQR.
# Una riga per (run_id, sample_id, query, index); quantili e target in scala originale.
PREDICTION_COLUMNS = (
    "run_id",  # str
    "sample_id",  # str, "split/area/riga"
    "query",  # int >= 0, numero della query (0..R-1); non è una feature
    "index",  # str, uno di INDICES
    "target_date",  # str ISO "YYYY-MM-DD"
    "horizon_days",  # int > 0
    "q10", "q50", "q90",  # float finiti, q10 <= q50 <= q90
    "y_raw",  # float, NaN ammesso solo dove y_valid è False
    "y_valid",  # bool
    "last_raw",  # float, ultimo valore osservato (persistenza)
)
PREDICTION_KEY = ("run_id", "sample_id", "query", "index")
_ISO_DATE = r"^\d{4}-\d{2}-\d{2}$"


def check_predictions(table: pd.DataFrame) -> None:
    """Verifica una tabella di predizioni; solleva ContractError al primo problema."""
    cols = set(table.columns)
    missing = [c for c in PREDICTION_COLUMNS if c not in cols]
    if missing:
        raise ContractError(f"colonne mancanti: {missing}")
    extra = sorted(cols - set(PREDICTION_COLUMNS))
    if extra:
        raise ContractError(f"colonne non previste dal contratto: {extra}")

    if table.duplicated(list(PREDICTION_KEY)).any():
        raise ContractError(f"chiavi {PREDICTION_KEY} duplicate")
    bad_index = sorted(set(table["index"]) - set(INDICES))
    if bad_index:
        raise ContractError(f"index: valori non ammessi {bad_index}, attesi {INDICES}")
    if (table["query"] < 0).any():
        raise ContractError("query: deve essere >= 0")
    if not (table["horizon_days"] > 0).all():
        raise ContractError("horizon_days: deve essere > 0")
    dates = table["target_date"].astype(str)
    if not dates.str.match(_ISO_DATE).all() or pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce").isna().any():
        raise ContractError("target_date: attesa data ISO YYYY-MM-DD")

    for col in ("q10", "q50", "q90"):
        if not np.isfinite(table[col].to_numpy(dtype=float)).all():
            raise ContractError(f"{col}: contiene valori non finiti")
    if ((table["q10"] > table["q50"]) | (table["q50"] > table["q90"])).any():
        raise ContractError("quantili non ordinati: serve q10 <= q50 <= q90")

    valid = table["y_valid"].astype(bool).to_numpy()
    if not np.isfinite(table["y_raw"].to_numpy(dtype=float)[valid]).all():
        raise ContractError("y_raw: valori non finiti su target validi")


def gather_days(
    states: torch.Tensor, query_idx: torch.Tensor, valid: torch.Tensor | None = None
) -> torch.Tensor:
    """Legge gli stati dei giorni richiesti: B×L×H, B×R -> B×R×H.

    Serve a tutti i modelli ricorrenti: la testa vede solo i giorni richiesti, mai l'ultimo
    stato della sequenza paddata. Se `valid` (B×L bool) è dato, ogni query deve cadere su un
    giorno reale.
    """
    L = states.shape[1]
    if ((query_idx < 0) | (query_idx >= L)).any():
        raise ContractError(f"query_idx: indici fuori dalla sequenza [0, {L})")
    if valid is not None and not torch.gather(valid, 1, query_idx).all():
        raise ContractError("query_idx: query su un giorno di padding")
    index = query_idx.unsqueeze(-1).expand(-1, -1, states.shape[-1])
    return torch.gather(states, 1, index)


def check_batch(batch: dict) -> None:
    """Verifica che un batch rispetti il contratto; solleva ContractError al primo problema.

    Controlla chiavi esatte (nessuna chiave estranea, ad es. future_noise), shape e dtype,
    finitezza degli input, padding solo in coda e query su giorni futuri reali.
    """
    keys = set(batch)
    missing = [k for k in BATCH_KEYS if k not in keys]
    if missing:
        raise ContractError(f"chiavi mancanti: {missing}")
    extra = sorted(keys - set(BATCH_KEYS))
    if extra:
        raise ContractError(f"chiavi non previste dal contratto: {extra}")

    dims = _check_shapes(batch)
    B, L = dims["B"], dims["L"]

    if not isinstance(batch["sample_id"], list) or len(batch["sample_id"]) != B:
        raise ContractError(f"sample_id: attesa una lista di {B} stringhe")

    for key in ("veg", "last", "wx", "last_raw"):
        if not torch.isfinite(batch[key]).all():
            raise ContractError(f"{key}: contiene valori non finiti")
    valid = batch["y_valid"]
    for key in ("y", "y_raw"):
        if not torch.isfinite(batch[key][valid]).all():
            raise ContractError(f"{key}: valori non finiti su target validi")

    # Padding solo in coda: i giorni reali sono esattamente i primi history_len + future_len.
    n_real = batch["history_len"] + batch["future_len"]
    expected = torch.arange(L, device=n_real.device)[None, :] < n_real[:, None]
    if not torch.equal(batch["wx_valid"], expected):
        raise ContractError("wx_valid: non coincide con history_len + future_len seguiti da padding in coda")

    # Query: dentro la sequenza, su giorni futuri reali, strettamente crescenti.
    q = batch["query_idx"]
    h = batch["history_len"][:, None]
    if ((q < h) | (q >= n_real[:, None])).any():
        raise ContractError("query_idx: ogni query deve cadere su un giorno futuro reale")
    if q.shape[1] > 1 and not (q[:, 1:] > q[:, :-1]).all():
        raise ContractError("query_idx: le query devono essere strettamente crescenti")

    if not (batch["horizon_days"] > 0).all():
        raise ContractError("horizon_days: deve essere > 0")
