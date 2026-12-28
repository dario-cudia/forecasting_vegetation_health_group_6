"""Report delle run (owner C): una run in dettaglio, oppure il confronto fra run.

Una run: tabella delle metriche ufficiali per split e indice, da `run_manifest.json` e `metrics.json`
(Esperimenti §8).

Confronto: tabella di ablation sulla validazione interna, dai soli manifest (Esperimenti §2.4 e §8).
Per ogni esperimento media e deviazione standard campionaria sui seed, e differenze appaiate per seed
con il riferimento:

    d_s = pinball_riferimento_s - pinball_candidato_s       Δ = media(d_s) / media(pinball_riferimento_s)

Positivo = miglioramento. E0a ed E0b sono deterministici: una sola run, confrontata con ogni seed.

    keep          Δ spaziale ≥ 1%, temporale non peggiore di oltre 1%, migliora in almeno 2 seed su 3
    drop          Δ spaziale < 1%, oppure temporale peggiore di oltre 1%
    inconclusive  guadagno medio ma non stabile fra i seed, meno di 3 seed appaiati, riferimento assente
    not_run       nessuna run completata

La decisione applica una soglia pratica, non un test di significatività: l'ultima parola è del gruppo.

Run di refit (`phase: refit` nel manifest): escluse dal confronto ed elencate, perché hanno già visto i tile
di validazione.

Run sintetiche (fake): segnalate, mai mescolate con quelle vere e mai scritte su file.

Uso:  python -m src.report CARTELLA_DELLA_RUN
      python -m src.report --runs runs --out results/experiments.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import INDICES, ContractError

REPORT_METRICS = ("n_items", "pinball_loss", "crps", "mase", "rmse", "mae", "coverage", "interval_width")

# Esperimenti obbligatori e loro riferimento (Esperimenti §4). Le varianti dichiarano il proprio nel manifest.
CORE_EXPERIMENTS = {
    "E0a": None, "E0b": "E0a", "E1": "E0a", "E2": "E1", "E2F": "E2",
    "E3": "E2", "E4a": "E3", "E4b": "E4a", "E5": "E4b", "E6": "E5",
}
DETERMINISTIC = ("E0a", "E0b")
POST_REFIT = ("E10a", "E10b")  # dopo il refit la validazione è già vista: fuori dall'ablation
PHASES = ("tuning", "refit")  # nel confronto entra solo il tuning
STATUSES = ("completed", "failed", "interrupted")
SAME_FOR_ALL = ("data_hash", "split_hash", "metric_version")
RUN_FIELDS = (
    "experiment_id", "reference_id", "run_id", "seed", "status", "phase", *SAME_FOR_ALL, "model_params", "wall_time_s",
    "val_spatial_pinball", "val_temporal_pinball", "notes", "synthetic",
)
MIN_GAIN = 0.01  # guadagno spaziale minimo, relativo
MAX_TEMPORAL_LOSS = 0.01  # peggioramento temporale tollerato, relativo
MIN_SEEDS = 3


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{path}: file della run mancante")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractError(f"{path}: JSON non valido ({exc})") from exc


def summary_table(run_dir: str | Path) -> pd.DataFrame:
    """Una riga per (split, indice), colonne REPORT_METRICS; null in metrics.json diventa NaN."""
    metrics = _read_json(Path(run_dir) / "metrics.json")
    rows, keys = [], []
    for split, per_index in metrics.items():
        for name in INDICES:
            values = per_index[name]
            rows.append([values.get(m) for m in REPORT_METRICS])
            keys.append((split, name))
    index = pd.MultiIndex.from_tuples(keys, names=["split", "index"])
    return pd.DataFrame(rows, index=index, columns=list(REPORT_METRICS)).astype(float)


def render(run_dir: str | Path) -> str:
    """Testo del report: intestazione della run, tabella, metrica di selezione per split."""
    run_dir = Path(run_dir)
    manifest = _read_json(run_dir / "run_manifest.json")
    metrics = _read_json(run_dir / "metrics.json")
    lines = []
    if manifest.get("synthetic"):
        lines.append("!!! RUN SINTETICA (fake): numeri non validi per i risultati !!!")
    lines.append(f"run {manifest.get('run_id')}  esperimento {manifest.get('experiment_id')}  "
                 f"seed {manifest.get('seed')}  stato {manifest.get('status')}  "
                 f"best_epoch {manifest.get('best_epoch')}")
    lines.append("")
    table = summary_table(run_dir)
    table["n_items"] = table["n_items"].astype("Int64")
    lines.append(table.to_string(float_format=lambda v: f"{v:.6f}"))
    lines.append("")
    lines.append("metrica di selezione (media pinball sui 3 indici):")
    for split, per_index in metrics.items():
        value = per_index.get("selection_metric")
        lines.append(f"  {split}: {'NA' if value is None else f'{value:.6f}'}")
    return "\n".join(lines)


def load_runs(runs_dir: str | Path) -> list[dict]:
    """Manifest di tutte le run sotto `runs_dir`, in ordine di percorso."""
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"{runs_dir}: cartella delle run mancante")
    runs = []
    for path in sorted(runs_dir.rglob("run_manifest.json")):
        manifest = _read_json(path)
        missing = [f for f in RUN_FIELDS if f not in manifest]
        if missing:
            raise ContractError(f"{path}: campi mancanti {missing}")
        runs.append(manifest)
    return runs


def _check_comparable(runs: Sequence[dict]) -> None:
    """Solleva ContractError se le run non si possono mettere nella stessa tabella."""
    ids = [r["run_id"] for r in runs]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise ContractError(f"run_id ripetuti {repeated}")
    if len({bool(r["synthetic"]) for r in runs}) > 1:
        fake = [r["run_id"] for r in runs if r["synthetic"]]
        raise ContractError(f"run sintetiche mescolate con run vere: {fake}")
    for r in runs:
        if r["status"] not in STATUSES:
            raise ContractError(f"{r['run_id']}: status {r['status']!r} non ammesso, attesi {STATUSES}")
        expected = CORE_EXPERIMENTS.get(r["experiment_id"], r["reference_id"])
        if r["reference_id"] != expected:
            raise ContractError(
                f"{r['run_id']}: reference_id {r['reference_id']!r}, il protocollo prevede {expected!r}"
            )

    completed = [r for r in runs if r["status"] == "completed"]
    for field in SAME_FOR_ALL:
        by_value: dict = {}
        for r in completed:
            by_value.setdefault(r[field], []).append(r["run_id"])
        if len(by_value) > 1 or None in by_value:
            raise ContractError(f"{field} mancante o diverso fra le run, confronto non valido: {by_value}")

    by_seed: dict = {}
    for r in completed:
        seed = "unica" if r["experiment_id"] in DETERMINISTIC else r["seed"]
        by_seed.setdefault((r["experiment_id"], seed), []).append(r["run_id"])
    for (experiment, seed), same in by_seed.items():
        if len(same) > 1:
            raise ContractError(
                f"{experiment}: più run completate per lo stesso seed ({seed}): {same}. "
                "Tenere in questa cartella solo quella valida, scelta senza guardare le metriche"
            )


def _values(runs: Sequence[dict], field: str) -> np.ndarray:
    """Valori del campo, NaN dove non misurato."""
    return np.array([np.nan if r[field] is None else r[field] for r in runs], dtype=float)


def _std(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")


def _pairs(candidate: Sequence[dict], reference: Sequence[dict]) -> list[tuple[dict, dict]]:
    """(candidato, riferimento) con lo stesso seed; un riferimento deterministico vale per ogni seed."""
    if reference and reference[0]["experiment_id"] in DETERMINISTIC:
        return [(c, reference[0]) for c in candidate]
    by_seed = {r["seed"]: r for r in reference}
    return [(c, by_seed[c["seed"]]) for c in candidate if c["seed"] in by_seed]


def _relative_delta(diff: np.ndarray, reference: np.ndarray) -> float:
    return float(diff.mean() / reference.mean()) if reference.mean() != 0 else float("nan")


def _decide(row: dict, needed: int) -> tuple[str, str]:
    """(decisione, motivazione numerica) secondo Esperimenti §2.4."""
    n, improved = row["paired_seeds"], row["seeds_improved"]
    if n < needed:
        return "inconclusive", f"{n} seed appaiati con {row['reference_id']}, ne servono {needed}"
    spatial, temporal = row["delta_spatial"], row["delta_temporal"]
    if not np.isfinite([spatial, temporal]).all():
        return "inconclusive", "pinball non misurata"
    reason = f"spaziale {spatial:+.2%}, temporale {temporal:+.2%}, seed migliorati {improved}/{n}"
    if spatial < MIN_GAIN or temporal < -MAX_TEMPORAL_LOSS:
        return "drop", reason
    return ("keep" if 3 * improved >= 2 * n else "inconclusive"), reason


def _experiment_row(experiment: str, reference_id: str | None, runs: Sequence[dict]) -> dict:
    def completed(name: str | None) -> list[dict]:
        found = [r for r in runs if r["experiment_id"] == name and r["status"] == "completed"]
        return sorted(found, key=lambda r: (r["seed"] is None, r["seed"]))

    own, reference = completed(experiment), completed(reference_id)
    lost = [r for r in runs if r["experiment_id"] == experiment and r["status"] != "completed"]
    row = {
        "experiment_id": experiment,
        "reference_id": reference_id,
        "seeds": " ".join("-" if r["seed"] is None else str(r["seed"]) for r in own) or None,
        "not_completed": "; ".join(f"{r['run_id']} ({r['status']}): {r['notes']}" for r in lost) or None,
    }
    if not own:
        return {**row, "decision": "not_run"}

    sizes = {r["model_params"] for r in own}
    if len(sizes) > 1:
        raise ContractError(f"{experiment}: model_params diverso fra i seed {sorted(sizes, key=str)}, config diverse?")
    spatial, temporal = _values(own, "val_spatial_pinball"), _values(own, "val_temporal_pinball")
    row |= {
        "val_spatial_mean": float(spatial.mean()), "val_spatial_std": _std(spatial),
        "val_temporal_mean": float(temporal.mean()), "val_temporal_std": _std(temporal),
        "model_params": own[0]["model_params"], "wall_time_s": float(_values(own, "wall_time_s").mean()),
    }
    if reference_id is None:
        return row

    pairs = _pairs(own, reference)
    row["paired_seeds"] = len(pairs)
    row["seeds_improved"] = 0
    if pairs:
        mine, theirs = [c for c, _ in pairs], [r for _, r in pairs]
        ref_spatial, ref_temporal = _values(theirs, "val_spatial_pinball"), _values(theirs, "val_temporal_pinball")
        diff = ref_spatial - _values(mine, "val_spatial_pinball")
        row |= {
            "diff_spatial_mean": float(diff.mean()), "diff_spatial_std": _std(diff),
            "delta_spatial": _relative_delta(diff, ref_spatial),
            "delta_temporal": _relative_delta(ref_temporal - _values(mine, "val_temporal_pinball"), ref_temporal),
            "seeds_improved": int((diff > 0).sum()),
        }
    needed = 1 if experiment in DETERMINISTIC else MIN_SEEDS
    row["decision"], row["reason"] = _decide(row, needed)
    return row


COMPARISON_COLUMNS = (
    "reference_id", "seeds", "val_spatial_mean", "val_spatial_std", "val_temporal_mean", "val_temporal_std",
    "paired_seeds", "diff_spatial_mean", "diff_spatial_std", "delta_spatial", "delta_temporal", "seeds_improved",
    "model_params", "wall_time_s", "decision", "reason", "not_completed",
)
_INTEGER_COLUMNS = ("paired_seeds", "seeds_improved", "model_params")


def compare_runs(runs: Sequence[dict]) -> pd.DataFrame:
    """Tabella di ablation, una riga per esperimento: prima gli obbligatori, poi le varianti."""
    unknown = {r["run_id"]: r["phase"] for r in runs if r["phase"] not in PHASES}
    if unknown:
        raise ContractError(f"phase non ammessa {unknown}, attese {PHASES}")
    runs = [r for r in runs if r["phase"] == "tuning" and r["experiment_id"] not in POST_REFIT]
    _check_comparable(runs)
    references = dict(CORE_EXPERIMENTS)
    for r in sorted(runs, key=lambda r: r["experiment_id"]):
        known = references.setdefault(r["experiment_id"], r["reference_id"])
        if known != r["reference_id"]:
            raise ContractError(f"{r['run_id']}: reference_id {r['reference_id']!r}, altre run hanno {known!r}")
    rows = [_experiment_row(experiment, reference, runs) for experiment, reference in references.items()]
    table = pd.DataFrame(rows).set_index("experiment_id").reindex(columns=list(COMPARISON_COLUMNS))
    return table.astype(dict.fromkeys(_INTEGER_COLUMNS, "Int64"))


def render_comparison(table: pd.DataFrame, synthetic: bool = False) -> str:
    """Versione da terminale: le colonne principali, poi motivazioni e run non completate."""
    lines = ["!!! RUN SINTETICHE (fake): numeri non validi per i risultati !!!", ""] if synthetic else []

    def pm(row, split):
        mean, std = row[f"val_{split}_mean"], row[f"val_{split}_std"]
        return "NA" if pd.isna(mean) else f"{mean:.6f}" + ("" if pd.isna(std) else f" ± {std:.6f}")

    def show(value, fmt):
        return "NA" if pd.isna(value) else format(value, fmt)

    lines.append(pd.DataFrame({
        "rif.": table["reference_id"].fillna("-"),
        "seed": table["seeds"].fillna("-"),
        "pinball spaziale": [pm(r, "spatial") for _, r in table.iterrows()],
        "pinball temporale": [pm(r, "temporal") for _, r in table.iterrows()],
        "guadagno spaziale": [show(v, "+.2%") for v in table["delta_spatial"]],
        "parametri": [show(v, "d") for v in table["model_params"]],
        "tempo s": [show(v, ".1f") for v in table["wall_time_s"]],
        "decisione": table["decision"].fillna("-"),
    }, index=table.index).to_string())
    for title, column in (("motivazioni:", "reason"), ("run non completate:", "not_completed")):
        notes = table[column].dropna()
        if len(notes):
            lines += ["", title, *(f"  {experiment}: {text}" for experiment, text in notes.items())]
    return "\n".join(lines)


def _compare(runs_dir: str, out: str | None) -> None:
    runs = load_runs(runs_dir)
    table = compare_runs(runs)
    synthetic = any(r["synthetic"] for r in runs)
    if out and synthetic:
        raise ContractError("run sintetiche: la tabella non si scrive nei risultati")
    print(render_comparison(table, synthetic))
    refit = [r["run_id"] for r in runs if r["phase"] == "refit"]
    if refit:
        print(f"\nrun di refit escluse dal confronto: {', '.join(refit)}")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, na_rep="NA", lineterminator="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.report", description="Report di una run o confronto fra run.")
    parser.add_argument("run_dir", nargs="?", help="cartella di una run (con run_manifest.json e metrics.json)")
    parser.add_argument("--runs", help="cartella con più run da confrontare")
    parser.add_argument("--out", help="CSV del confronto, ad es. results/experiments.csv (solo con --runs)")
    args = parser.parse_args(argv)
    if (args.run_dir is None) == (args.runs is None):
        parser.error("indicare una cartella di run oppure --runs")
    if args.out and args.runs is None:
        parser.error("--out richiede --runs")
    try:
        if args.runs is None:
            print(render(args.run_dir))
        else:
            _compare(args.runs, args.out)
    except (FileNotFoundError, ContractError) as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
