"""Ensemble di seed (E10a) e calibrazione conforme degli intervalli (E10b), owner C.

Tutto lavora sulla tabella delle predizioni del contratto, in scala originale.

E10a  media aritmetica di ogni quantile fra i membri (Vincentization). I quantili ordinati restano
      ordinati. Non sono i quantili della miscela delle distribuzioni.

E10b  Conformalized Quantile Regression, livello fisso 80%. Per ogni passo e indice, sulle finestre
      dei 9 tile di calibrazione:

          score = max(q10 - y, y - q90)
          s     = k-esimo score in ordine crescente, k = ceil((n + 1) * 0.8), senza interpolazione

      e poi [q10 - s, q90 + s], mediana invariata; s negativo restringe l'intervallo.

La copertura dell'80% è garantita solo se le finestre sono scambiabili. Qui si sovrappongono nel
tempo e i test OOD vengono da altre distribuzioni: la garanzia non vale, si misura e si riporta.
La copertura sulle stesse finestre usate per stimare s è descrittiva, non una verifica.

Il comando legge le predizioni dei seed sulle finestre di calibrazione (`predictions/calibration.csv` nella
cartella di ogni run), ne fa l'ensemble e scrive nella cartella `--out`:

    cqr.json          i 9 coefficienti, letti da `src.evaluate`
    calibration.json  gli hash dei modelli calibrati: freeze e valutazione verificano che siano quelli congelati

Con una sola run (ad es. LightGBM, deterministico) si calibra quella, senza `--ensemble`.

Uso:  python -m src.calibrate --runs runs/e6_seed42 runs/e6_seed43 runs/e6_seed44 --ensemble e10a \\
          --splits splits/splits.json --out runs/e10b
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import INDICES, PREDICTION_COLUMNS, PREDICTION_KEY, ContractError, check_predictions
from src.files import hash_files, hash_split, sha256_file, write_json
from src.metrics_wrapper import N_STEPS, table_to_arrays

QUANTILE_COLUMNS = ["q10", "q50", "q90"]
CALIBRATION_SPLIT = "train"  # i tile di calibrazione vengono dal train, mai dagli split ufficiali
FORMAT_VERSION = 1
RUN_MANIFEST, CQR_FILE, RECORD_FILE = "run_manifest.json", "cqr.json", "calibration.json"
PREDICTIONS = Path("predictions") / "calibration.csv"


def _single_run(table: pd.DataFrame) -> str:
    runs = sorted(table["run_id"].unique())
    if len(runs) != 1:
        raise ContractError(f"run_id: attesa una sola run per tabella, trovate {runs}")
    return runs[0]


def ensemble_quantiles(tables: Sequence[pd.DataFrame], run_id: str) -> pd.DataFrame:
    """E10a: media dei quantili di 2 o più run sulle stesse finestre; ordine delle righe della prima."""
    if len(tables) < 2:
        raise ValueError(f"ensemble: servono almeno 2 membri, trovati {len(tables)}")
    for t in tables:
        check_predictions(t)
    runs = [_single_run(t) for t in tables]
    if len(set(runs)) != len(runs):
        raise ContractError(f"ensemble: run_id ripetuti {runs}")

    key = [c for c in PREDICTION_KEY if c != "run_id"]
    data_columns = [c for c in PREDICTION_COLUMNS if c not in PREDICTION_KEY and c not in QUANTILE_COLUMNS]
    first = tables[0].set_index(key)
    quantiles = [first[QUANTILE_COLUMNS].to_numpy(dtype=float)]
    for run, t in zip(runs[1:], tables[1:], strict=True):
        other = t.set_index(key)
        if len(other) != len(first) or not first.index.isin(other.index).all():
            raise ContractError(f"ensemble: {run} e {runs[0]} non hanno le stesse finestre, query e indici")
        other = other.loc[first.index]
        for c in data_columns:
            if not first[c].equals(other[c]):
                raise ContractError(f"ensemble: {c} diverso fra {run} e {runs[0]}, dati non allineati")
        quantiles.append(other[QUANTILE_COLUMNS].to_numpy(dtype=float))
    same = [(a, b) for (a, qa), (b, qb) in combinations(zip(runs, quantiles, strict=True), 2) if np.array_equal(qa, qb)]
    if same:
        raise ContractError(f"ensemble: membri identici {same}, stesso checkpoint o modello deterministico")

    out = tables[0].reset_index(drop=True).assign(run_id=run_id)
    out[QUANTILE_COLUMNS] = np.mean(quantiles, axis=0)
    check_predictions(out)
    return out


def conformal_rank(n: int) -> int | None:
    """k = ceil((n + 1) * 0.8), contato da 1; None se k > n (correzione non disponibile).

    Conti interi (0.8 = 4/5), così il risultato non dipende dagli arrotondamenti.
    """
    k = (4 * (n + 1) + 4) // 5
    return k if k <= n else None


@dataclass(frozen=True)
class CqrCell:
    query: int
    index: str
    n: int  # target validi usati
    k: int | None  # posizione dello score scelto, contata da 1
    s: float | None  # correzione in scala originale; None = non disponibile


@dataclass(frozen=True)
class Cqr:
    """I 9 coefficienti (passo × indice) stimati sulle predizioni di `model_run_id`."""

    model_run_id: str
    split_hash: str
    n_windows: int
    cells: tuple[CqrCell, ...]

    def cell(self, query: int, index: str) -> CqrCell:
        return next(c for c in self.cells if (c.query, c.index) == (query, index))

    def check_usable(self, model_run_id: str) -> None:
        """Solleva ContractError se i coefficienti non valgono per le predizioni di `model_run_id`."""
        if model_run_id != self.model_run_id:
            raise ContractError(f"CQR: stimata su {self.model_run_id}, predizioni di {model_run_id}")
        unavailable = [(c.query, c.index) for c in self.cells if c.s is None]
        if unavailable:
            raise ContractError(f"CQR: correzione non disponibile, troppi pochi dati, per {unavailable}")

    def apply(self, table: pd.DataFrame, run_id: str) -> tuple[pd.DataFrame, float]:
        """E10b: tabella corretta e quota di righe con un estremo riportato sulla mediana.

        Vale solo per le predizioni dello stesso modello e per i tre passi ufficiali.
        """
        table_to_arrays(table)  # una sola run, tre passi × tre indici per ogni finestra
        self.check_usable(_single_run(table))

        by_cell = {(c.query, c.index): c.s for c in self.cells}
        s = np.array([by_cell[key] for key in zip(table["query"], table["index"], strict=True)])
        q50 = table["q50"].to_numpy(dtype=float)
        low, high = table["q10"].to_numpy(dtype=float) - s, table["q90"].to_numpy(dtype=float) + s
        projected = float(((low > q50) | (high < q50)).mean())
        out = table.assign(run_id=run_id, q10=np.minimum(low, q50), q90=np.maximum(high, q50))
        check_predictions(out)
        return out, projected

    def save(self, path: str | Path) -> Path:
        return write_json(path, {"format_version": FORMAT_VERSION, **asdict(self)})


def fit_cqr(table: pd.DataFrame, calibration_ids: Iterable[str], *, split_hash: str) -> Cqr:
    """Stima le 9 correzioni. `table` deve coprire tutte e sole le finestre di calibrazione."""
    sample_ids, pred, target = table_to_arrays(table)
    foreign = sorted({s.split("/", 1)[0] for s in sample_ids} - {CALIBRATION_SPLIT})
    if foreign:
        raise ContractError(f"CQR: finestre di split vietati {foreign}, ammesso solo {CALIBRATION_SPLIT!r}")
    expected, got = set(calibration_ids), set(sample_ids)
    if expected != got:
        raise ContractError(
            "CQR: le predizioni non coprono esattamente le finestre di calibrazione: "
            f"in più {sorted(got - expected)[:5]}, mancano {sorted(expected - got)[:5]}"
        )

    scores = np.maximum(pred[..., 0] - target, target - pred[..., 2])  # N×3×3, NaN se target non valido
    cells = []
    for q in range(N_STEPS):
        for i, name in enumerate(INDICES):
            ordered = np.sort(scores[:, q, i][np.isfinite(scores[:, q, i])])
            k = conformal_rank(ordered.size)
            cells.append(CqrCell(q, name, int(ordered.size), k, None if k is None else float(ordered[k - 1])))
    return Cqr(_single_run(table), split_hash, len(sample_ids), tuple(cells))


def load_cqr(path: str | Path, *, split_hash: str) -> Cqr:
    """Rilegge i coefficienti e verifica che vengano dallo split `split_hash`."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.pop("format_version", None) != FORMAT_VERSION:
        raise ContractError(f"{path.name}: non è un file CQR scritto da src.calibrate")
    if data["split_hash"] != split_hash:
        raise ContractError(f"{path.name}: stimato sullo split {data['split_hash']}, atteso {split_hash}")
    return Cqr(**{**data, "cells": tuple(CqrCell(**c) for c in data["cells"])})


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{path}: file mancante")
    return json.loads(path.read_text(encoding="utf-8"))


def check_members(run_id: str, members: Sequence[str], infos: Mapping[str, dict]) -> None:
    """I membri di un ensemble sono seed diversi dello stesso esperimento. `infos`: manifest per run_id."""
    unknown = [m for m in members if m not in infos]
    if unknown:
        raise ContractError(f"{run_id}: membri {unknown} assenti dalle run indicate")
    experiments = sorted({infos[m]["experiment_id"] for m in members})
    if len(experiments) > 1:
        raise ContractError(f"{run_id}: membri di esperimenti diversi {experiments}, serve lo stesso modello")
    seeds = [infos[m]["seed"] for m in members]
    if len(set(seeds)) < len(seeds):
        raise ContractError(f"{run_id}: seed ripetuti fra i membri {seeds}")


def _calibration_ids(splits: dict, path: Path) -> list[str]:
    """Unico punto che conosce il formato di splits.json (proposta: `sample_ids` -> subset -> lista)."""
    ids = splits.get("sample_ids", {}).get("calibration")
    if not ids:
        raise ContractError(f"{path.name}: manca la lista sample_ids.calibration delle finestre di calibrazione")
    return ids


def _read_member(folder: Path, split_hash: str) -> tuple[dict, pd.DataFrame]:
    info = read_json(folder / RUN_MANIFEST)
    run_id = info["run_id"]
    if info["synthetic"] is not False:
        raise ContractError(f"{run_id}: run sintetica, vietata nella calibrazione")
    if info["status"] != "completed":
        raise ContractError(f"{run_id}: status {info['status']!r}, serve una run completata")
    if info["split_hash"] != split_hash:
        raise ContractError(f"{run_id}: split_hash {info['split_hash']}, atteso {split_hash}")
    path = folder / PREDICTIONS
    if not path.is_file():
        raise FileNotFoundError(f"{path}: predizioni sulle finestre di calibrazione mancanti")
    table = pd.read_csv(path, dtype={"sample_id": str})
    check_predictions(table)
    if (got := _single_run(table)) != run_id:
        raise ContractError(f"{path}: predizioni di {got}, attese quelle di {run_id}")
    return info, table


def _describe(table: pd.DataFrame) -> dict[str, float]:
    valid = table[table["y_valid"].astype(bool)]
    inside = (valid["q10"] <= valid["y_raw"]) & (valid["y_raw"] <= valid["q90"])
    return {"coverage": float(inside.mean()), "width": float((valid["q90"] - valid["q10"]).mean())}


def calibrate(
    out: str | Path, *, runs: Sequence[str | Path], splits_path: str | Path, ensemble: str | None
) -> tuple[Cqr, dict]:
    """Stima la CQR sull'ensemble delle run (o sull'unica run) e scrive `cqr.json` e `calibration.json`."""
    out, splits_path = Path(out), Path(splits_path)
    if (out / CQR_FILE).exists():
        raise ContractError(f"{out / CQR_FILE}: esiste già, usare un'altra cartella")
    splits = read_json(splits_path)
    split_hash, calibration_ids = hash_split(splits), _calibration_ids(splits, splits_path)

    infos, tables, members, predictions = {}, [], {}, {}
    for folder in map(Path, runs):
        info, table = _read_member(folder, split_hash)
        run_id = info["run_id"]
        infos[run_id], members[run_id] = info, hash_files(folder)
        predictions[run_id] = sha256_file(folder / PREDICTIONS)
        tables.append(table)
    if ensemble is None:
        base, = tables
    else:
        check_members(ensemble, list(infos), infos)
        base = ensemble_quantiles(tables, ensemble)

    cqr = fit_cqr(base, calibration_ids, split_hash=split_hash)
    corrected, projected = cqr.apply(base, out.name)
    record = {
        "base": cqr.model_run_id,
        "members": members,
        "predictions": predictions,
        "split_hash": split_hash,
        "n_windows": cqr.n_windows,
        "descriptive": {"before": _describe(base), "after": _describe(corrected), "projected": projected},
    }
    write_json(out / RECORD_FILE, record)
    cqr.save(out / CQR_FILE)
    return cqr, record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.calibrate", description="Ensemble di seed e CQR.")
    parser.add_argument("--runs", nargs="+", required=True, help="cartelle dei seed, o di un solo modello")
    parser.add_argument("--ensemble", help="run_id dell'ensemble, obbligatorio con più run (ad es. e10a)")
    parser.add_argument("--splits", default="splits/splits.json")
    parser.add_argument("--out", required=True, help="cartella di uscita; il nome è il run_id della CQR (e10b)")
    args = parser.parse_args(argv)
    if (len(args.runs) > 1) != (args.ensemble is not None):
        parser.error("--ensemble va indicato con due o più run, e solo in quel caso")
    try:
        cqr, record = calibrate(args.out, runs=args.runs, splits_path=args.splits, ensemble=args.ensemble)
    except (FileNotFoundError, ContractError) as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 2
    print(pd.DataFrame([asdict(c) for c in cqr.cells]).to_string(index=False, float_format=lambda v: f"{v:+.6f}"))
    before, after = record["descriptive"]["before"], record["descriptive"]["after"]
    print(f"\n{cqr.model_run_id}, {cqr.n_windows} finestre di calibrazione")
    print(f"copertura {before['coverage']:.1%} -> {after['coverage']:.1%}, "
          f"ampiezza {before['width']:.4f} -> {after['width']:.4f}")
    print("copertura descrittiva, sugli stessi dati della stima: non è una verifica")
    print(f"scritti {CQR_FILE} e {RECORD_FILE} in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
