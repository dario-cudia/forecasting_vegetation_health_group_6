"""Lettura delle aree e valutazione con le metriche ufficiali (owner C).

Settimana 1: formato del test nascosto. Ogni area è una coppia `<area>.npz` + `<area>.json`,
con `target` e `target_mask` (True = target mancante). Il nome dell'area è il nome del file,
usato come stringa opaca: tile Sentinel-2 in train, ID e OOD-T, cella di latitudine (es. `45.25`)
in OOD-S e nel test nascosto (protocol_decisions.md §6, PIANO_AZIONE.md).

Il lettore carica solo le chiavi che servono alla valutazione e non tocca mai `future_noise`.
`targets_table` costruisce la parte "verità" della tabella delle predizioni del contratto;
`evaluate_split` la passa al wrapper delle metriche ufficiali con la persistenza calcolata
sugli array grezzi.

Valutazione finale (Roadmap §8–9): `evaluate_frozen` legge un manifest congelato, controlla che ogni
file sia quello del freeze e che nessuna run sia finta, fallita o di un altro split, poi fa prevedere
i modelli su finestre senza etichette. I target si aggiungono solo per calcolare le metriche. Qui non
si stima nulla. Ogni split si valuta una sola volta per configurazione congelata: se la cartella in
`runs/final` o la tabella versionata in `results/` esiste già, il comando si ferma.

Manifest, scritto da `src.freeze` (percorsi relativi alla sua cartella; membri e base prima di chi li usa):

    {"format_version": 1, "synthetic": false, "commit": ..., "data_hash": ..., "split_hash": ...,
     "fit_ids_hash": ..., "metric_version": SHA-256 di src/metrics.py, "target_threshold": 1.0,
     "models": [
       {"run_id": "e6_seed42", "kind": "network", "run_dir": "e6_seed42",
        "files": {"run_manifest.json": SHA-256, "model.pt": SHA-256, ...}},
       {"run_id": "e10a", "kind": "ensemble", "members": ["e6_seed42", ...]},
       {"run_id": "e10b", "kind": "cqr", "base": "e10a", "run_dir": "e10b",
        "files": {"cqr.json": SHA-256, "calibration.json": SHA-256}}]}

`fit_ids_hash` è unico: tutti i modelli finali usano le stesse finestre di fit (Esperimenti §6.1).

`files` elenca tutti i file che stanno direttamente nella cartella della run. Un loader legge solo quelli,
mai le sottocartelle, che non sono congelate.

Ogni altro `kind` ha un loader: funzione (run_dir, manifest) -> predict; verifica che il modello venga da
`split_hash` e `fit_ids_hash` del manifest. Poi
predict(finestre senza etichette, cartella dello split, run_id) -> (tabella delle predizioni, diagnostiche).
C'è quello di E0a (`persistence`); `lightgbm_loader` aspetta gli aggregati di A, le reti l'inferenza di B.

Uso:  python -m src.evaluate --frozen-config runs/final_manifest.json --split id
      python -m src.evaluate --frozen-config runs/final_manifest.json --split hidden --folder CARTELLA
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import pandas as pd

from src.baselines import LightGBMBaseline, PersistenceBaseline
from src.calibrate import CQR_FILE, RECORD_FILE, RUN_MANIFEST, ensemble_quantiles, load_cqr, read_json
from src.contracts import INDICES, PREDICTION_COLUMNS, ContractError, check_predictions
from src.files import sha256_file, write_json
from src.metrics import TARGET_NAMES, last_observation
from src.metrics_wrapper import LAST_RAW_TOL, N_STEPS, naive_from_arrays, official_metrics

# Chiavi del .npz lette dal valutatore. future_noise è escluso di proposito.
REQUIRED_KEYS = ("history", "history_mask", "history_timestamps", "target", "target_mask", "target_timestamps")
HISTORY_COLUMNS = tuple(f"target_history_{name}" for name in TARGET_NAMES)
# Colonne della tabella delle predizioni che dipendono solo dai dati (manca run_id e i quantili).
TARGET_COLUMNS = ("sample_id", "query", "index", "target_date", "horizon_days", "y_raw", "y_valid", "last_raw")

MANIFEST_VERSION = 1
MODEL_FILE = "model.json"  # nome fisso nella cartella della run
SAME_AS_FROZEN = ("data_hash", "split_hash", "fit_ids_hash", "metric_version")
FROZEN_FIELDS = ("format_version", "synthetic", "commit", *SAME_AS_FROZEN, "target_threshold", "models")
# Split ufficiali: cartella, numero di finestre e data_fingerprint della release (Esperimenti §2.1).
OFFICIAL_SPLITS = {
    "id": ("val_chopped_multi_output_clear_sky", 3336,
           "e8b0987582c2b8a04ad76e6a8165186fb359cb91165af2700e5ed2e49814404b"),
    "ood-s": ("ood-s_chopped_multi_output_clear_sky", 25576,
              "646920fd6545caab249b260e6efe9319790c7dc30559d7425e57237a23d47bcc"),
    "ood-t": ("ood-t_chopped_multi_output_clear_sky", 6511,
              "0f0f64a1a413a337d5a9529a3611761c643199b05e924b0c8a55c1fa71ea8902"),
}
HIDDEN = "hidden"
METRICS_SCRIPT = Path(__file__).with_name("metrics.py")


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


def data_fingerprint(folder: str | Path) -> str:
    """SHA-256 di nomi e contenuto delle aree di una cartella (`.npz` e relativo `.json`).

    Nei `.json` i fine riga non contano: git li converte in CRLF su Windows. Gli altri file, come lo
    `scaler.json` che non si usa, restano fuori.
    """
    digest = hashlib.sha256()
    for npz in sorted(Path(folder).glob("*.npz"), key=lambda p: p.name):
        meta = npz.with_suffix(".json").read_bytes().replace(b"\r\n", b"\n")
        for name, content in ((npz.name, npz.read_bytes()), (f"{npz.stem}.json", meta)):
            digest.update(f"{name}\0{hashlib.sha256(content).hexdigest()}\n".encode())
    return digest.hexdigest()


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


Predictor = Callable[[pd.DataFrame, Path, str], tuple[pd.DataFrame, dict]]
Loader = Callable[[Path, Mapping], Predictor]


def _load_persistence(run_dir: Path, manifest: Mapping) -> Predictor:
    model = PersistenceBaseline.load(
        run_dir / MODEL_FILE, split_hash=manifest["split_hash"], fit_ids_hash=manifest["fit_ids_hash"])
    return lambda windows, folder, run_id: (model.predict(windows, run_id), {})


def lightgbm_loader(features_for: Callable[[Path, pd.DataFrame], pd.DataFrame]) -> Loader:
    """Loader di E0b. `features_for(cartella dello split, finestre)` restituisce gli aggregati causali."""

    def load(run_dir: Path, manifest: Mapping) -> Predictor:
        model = LightGBMBaseline.load(
            run_dir / MODEL_FILE, split_hash=manifest["split_hash"], fit_ids_hash=manifest["fit_ids_hash"])

        def predict(windows: pd.DataFrame, folder: Path, run_id: str) -> tuple[pd.DataFrame, dict]:
            table, crossing = model.predict(features_for(folder, windows), windows, run_id)
            return table, {"crossing_before_sort": crossing}

        return predict

    return load


LOADERS: dict[str, Loader] = {"persistence": _load_persistence}
PENDING = {  # tipi previsti dal protocollo ma non ancora collegabili
    "lightgbm": "mancano gli aggregati causali di A (vedi lightgbm_loader)",
    "network": "manca l'inferenza di B",
}


@dataclass(frozen=True)
class Evaluation:
    table: pd.DataFrame  # una riga per (run_id, indice), con tutte le metriche dello script ufficiale
    predictions: dict[str, pd.DataFrame]  # run_id -> tabella delle predizioni del contratto
    diagnostics: dict[str, dict]
    n_windows: int
    data_fingerprint: str  # file su cui si è valutato


def _check_manifest(manifest: dict) -> None:
    missing = [f for f in FROZEN_FIELDS if f not in manifest]
    if missing:
        raise ContractError(f"manifest congelato: campi mancanti {missing}")
    if manifest["format_version"] != MANIFEST_VERSION:
        raise ContractError(f"manifest congelato: versione {manifest['format_version']}, attesa {MANIFEST_VERSION}")
    if manifest["synthetic"] is not False:
        raise ContractError("manifest congelato: run sintetiche, vietate nella valutazione finale")
    if manifest["metric_version"] != sha256_file(METRICS_SCRIPT):
        raise ContractError("manifest congelato: metric_version non corrisponde a src/metrics.py")
    if not manifest["models"]:
        raise ContractError("manifest congelato: nessun elemento in models, servono i modelli da valutare")


def _run_dir(entry: dict, root: Path) -> Path:
    """Cartella della run, dopo aver verificato che i suoi file siano quelli del freeze."""
    for name in (entry["run_dir"], *entry["files"]):
        if PurePosixPath(name).is_absolute() or PureWindowsPath(name).is_absolute():
            raise ContractError(f"{entry['run_id']}: {name} deve essere un percorso relativo")
    folder = root / entry["run_dir"]
    for name, expected in entry["files"].items():
        if sha256_file(folder / name) != expected:
            raise ContractError(f"{entry['run_id']}: {name} è cambiato dopo il freeze")
    # I file nascosti (.DS_Store) li crea il sistema e nessun loader li legge.
    present = {p.name for p in folder.iterdir() if p.is_file() and not p.name.startswith(".")}
    unlisted = sorted(present - set(entry["files"]))
    if unlisted:
        raise ContractError(f"{entry['run_id']}: {unlisted} non sono fra i file congelati")
    return folder


def _require_frozen(entry: dict, name: str) -> None:
    if name not in entry["files"]:
        raise ContractError(f"{entry['run_id']}: {name} non è fra i file congelati")


def _check_run(entry: dict, folder: Path, frozen: dict) -> None:
    _require_frozen(entry, RUN_MANIFEST)
    run = json.loads((folder / RUN_MANIFEST).read_text(encoding="utf-8"))
    if run.get("synthetic") is not False:
        raise ContractError(f"{entry['run_id']}: run sintetica, vietata nella valutazione finale")
    expected = {"run_id": entry["run_id"], "status": "completed", **{f: frozen[f] for f in SAME_AS_FROZEN}}
    for field, value in expected.items():
        if run.get(field) != value:
            raise ContractError(f"{entry['run_id']}: {field} {run.get(field)!r} nella run, atteso {value!r}")


def _check_calibration(run_id: str, folder: Path, members: Sequence[str], files: Mapping[str, dict]) -> None:
    """I modelli calibrati devono essere, file per file, quelli congelati, già controllati da `_check_run`.

    Così la CQR non può venire da una run sintetica, fallita o di altri dati.
    """
    calibrated = read_json(folder / RECORD_FILE)["members"]
    if set(calibrated) != set(members):
        raise ContractError(f"{run_id}: calibrazione stimata su {sorted(calibrated)}, nel manifest {sorted(members)}")
    changed = [m for m in members if calibrated[m] != files.get(m)]
    if changed:
        raise ContractError(f"{run_id}: file cambiati dopo la calibrazione in {changed}, va ripetuta")


def load_frozen(
    manifest: dict, root: Path, loaders: Mapping[str, Loader] | None = None
) -> list[tuple[dict, object]]:
    """Controlla il manifest e carica tutti i modelli, senza aprire gli split: (voce del manifest, modello).

    `root` è la cartella del manifest. Lo usa anche il freeze: ciò che si congela è valutabile.
    """
    _check_manifest(manifest)
    loaders = LOADERS if loaders is None else loaders
    ready, known = [], {}
    for entry in manifest["models"]:
        run_id, kind = entry["run_id"], entry["kind"]
        if not re.fullmatch(r"\w[\w.-]*", run_id):
            raise ContractError(f"run_id {run_id!r}: ammessi solo lettere, cifre, punto, trattino e _")
        # Maiuscole e minuscole non bastano a distinguerli: su Windows e macOS i file si sovrascriverebbero.
        same = [k for k in known if k.casefold() == run_id.casefold()]
        if same:
            raise ContractError(f"run_id ripetuto {run_id}, c'è già {same[0]}")
        needed = entry["members"] if kind == "ensemble" else [entry["base"]] if kind == "cqr" else []
        absent = [r for r in needed if r not in known]
        if absent:
            raise ContractError(f"{run_id}: usa {absent}, che devono venire prima nel manifest")

        if kind == "ensemble":
            model = None
        elif kind == "cqr":
            _require_frozen(entry, CQR_FILE)
            _require_frozen(entry, RECORD_FILE)
            folder = _run_dir(entry, root)
            model = load_cqr(folder / CQR_FILE, split_hash=manifest["split_hash"])
            model.check_usable(entry["base"])
            members = known[entry["base"]].get("members", [entry["base"]])
            _check_calibration(run_id, folder, members, {r: e.get("files") for r, e in known.items()})
        elif kind in loaders:
            folder = _run_dir(entry, root)
            _check_run(entry, folder, manifest)
            model = loaders[kind](folder, manifest)
        else:
            raise ContractError(f"{run_id}: tipo {kind!r} non valutabile, {PENDING.get(kind, 'sconosciuto')}")
        ready.append((entry, model))
        known[run_id] = entry
    return ready


def _aligned(table: pd.DataFrame, windows: pd.DataFrame, run_id: str) -> pd.DataFrame:
    """Predizioni nell'ordine delle finestre; devono coprirle tutte e sole, con le stesse date e lo stesso `last`.

    Se date o `last_raw` non tornano, il modello ha previsto su dati diversi da quelli del suo sample_id.
    """
    key = ["sample_id", "query", "index"]
    check_predictions(table)
    got, expected = pd.MultiIndex.from_frame(table[key]), pd.MultiIndex.from_frame(windows[key])
    missing, extra = expected.difference(got), got.difference(expected)
    if len(missing) or len(extra):
        raise ContractError(f"{run_id}: predizioni mancanti {list(missing[:3])}, in più {list(extra[:3])}")
    table = table.set_index(got).reindex(expected).reset_index(drop=True)
    windows = windows.reset_index(drop=True)
    matches = {
        "target_date": table["target_date"].astype(str) == windows["target_date"].astype(str),
        "horizon_days": table["horizon_days"] == windows["horizon_days"],
        "last_raw": np.isclose(table["last_raw"], windows["last_raw"], rtol=0.0, atol=LAST_RAW_TOL, equal_nan=True),
    }
    for column, ok in matches.items():
        if not ok.all():
            wrong = list(windows.loc[~ok, "sample_id"].unique()[:3])
            raise ContractError(f"{run_id}: {column} diverso da quello delle finestre {wrong}")
    return windows.assign(run_id=run_id, **table[["q10", "q50", "q90"]])[list(PREDICTION_COLUMNS)]


def evaluate_frozen(
    manifest_path: str | Path,
    folder: str | Path,
    split: str,
    *,
    loaders: Mapping[str, Loader] | None = None,
    expected_windows: int | None = None,
    expected_fingerprint: str | None = None,
) -> Evaluation:
    """Previsioni e metriche ufficiali di tutti i modelli del manifest sulle aree di `folder`."""
    manifest_path, folder = Path(manifest_path), Path(folder)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path}: manifest congelato mancante")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = load_frozen(manifest, manifest_path.parent, loaders)

    areas = read_split(folder)
    if not areas:
        raise FileNotFoundError(f"{folder}: nessuna area (.npz) dello split {split!r}")
    n_windows = sum(a.target.shape[0] for a in areas)
    if expected_windows is not None and n_windows != expected_windows:
        raise ContractError(f"split {split!r}: {n_windows} finestre, la release ne ha {expected_windows}")
    fingerprint = data_fingerprint(folder)
    if expected_fingerprint is not None and fingerprint != expected_fingerprint:
        raise ContractError(f"split {split!r}: i file in {folder} non sono quelli della release")
    truth = pd.concat([targets_table(a, split) for a in areas], ignore_index=True)
    windows = truth.assign(y_raw=np.nan, y_valid=False)

    blind: dict[str, pd.DataFrame] = {}
    diagnostics: dict[str, dict] = {}
    for entry, model in models:
        run_id = entry["run_id"]
        if entry["kind"] == "ensemble":
            table, notes = ensemble_quantiles([blind[m] for m in entry["members"]], run_id), {}
        elif entry["kind"] == "cqr":
            table, projected = model.apply(blind[entry["base"]], run_id)
            notes = {"cqr_projected": projected}
        else:
            table, notes = model(windows.copy(), folder, run_id)
        blind[run_id], diagnostics[run_id] = _aligned(table, windows, run_id), notes

    predictions, rows = {}, []
    for run_id, table in blind.items():
        predictions[run_id] = table.assign(y_raw=truth["y_raw"], y_valid=truth["y_valid"])
        results = evaluate_split(predictions[run_id], areas, split, threshold=manifest["target_threshold"])
        rows += [{"run_id": run_id, "split": split, "index": name, **results[name]} for name in INDICES]
    return Evaluation(pd.DataFrame(rows), predictions, diagnostics, n_windows, fingerprint)


def write_evaluation(result: Evaluation, target: Path, record: dict) -> None:
    """Scrive la cartella della valutazione tutta insieme: se qualcosa va storto non ne resta metà."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=target.parent, prefix=f".{target.name}-"))
    try:
        (tmp / "predictions").mkdir()
        for run_id, table in result.predictions.items():
            table.to_csv(tmp / "predictions" / f"{run_id}.csv", index=False, lineterminator="\n")
        result.table.to_csv(tmp / "table.csv", index=False, na_rep="NA", lineterminator="\n")
        record = {**record, "n_windows": result.n_windows, "data_fingerprint": result.data_fingerprint,
                  "diagnostics": result.diagnostics}
        write_json(tmp / "evaluation.json", record)
        os.rename(tmp, target)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _run_final(args: argparse.Namespace) -> None:
    target = Path(args.out) / args.split
    summary = Path(args.results) / f"final_{args.split}.csv"  # versionata: vale anche per gli altri cloni
    done = [str(p) for p in (target, summary) if p.exists()]
    if done:
        raise ContractError(
            f"{' e '.join(done)}: split già valutato. Il protocollo lo permette una sola volta; dopo un bug "
            "tecnico, documentare il motivo in docs/protocol_decisions.md e spostare quanto indicato"
        )
    if args.split == HIDDEN:
        folder, expected, fingerprint = Path(args.folder), None, None
    else:
        name, expected, fingerprint = OFFICIAL_SPLITS[args.split]
        folder = Path(args.data_root) / name
    result = evaluate_frozen(args.frozen_config, folder, args.split, expected_windows=expected,
                             expected_fingerprint=fingerprint)

    manifest = Path(args.frozen_config)
    record = {
        "split": args.split,
        "manifest_sha256": sha256_file(manifest),
        "commit": json.loads(manifest.read_text(encoding="utf-8"))["commit"],
        "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    write_evaluation(result, target, record)
    summary.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(target / "table.csv", summary)
    shown = ["run_id", "index", "n_items", "rmse", "mase", "pinball_loss", "crps", "coverage", "interval_width"]
    print(result.table[shown].to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print(f"\nscritti {target} e {summary}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.evaluate", description="Valutazione finale, dopo il freeze.")
    parser.add_argument("--frozen-config", required=True, help="manifest congelato, ad es. runs/final_manifest.json")
    parser.add_argument("--split", required=True, choices=[*OFFICIAL_SPLITS, HIDDEN])
    parser.add_argument("--data-root", default="DATA", help="cartella degli split ufficiali")
    parser.add_argument("--folder", help="cartella del test nascosto (solo con --split hidden)")
    parser.add_argument("--out", default="runs/final", help="predizioni e tabella, una cartella per split")
    parser.add_argument("--results", default="results", help="copia versionabile della tabella")
    args = parser.parse_args(argv)
    if (args.split == HIDDEN) != (args.folder is not None):
        parser.error("--folder è obbligatorio con --split hidden e non ammesso con gli altri")
    try:
        _run_final(args)
    except (FileNotFoundError, ContractError) as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
