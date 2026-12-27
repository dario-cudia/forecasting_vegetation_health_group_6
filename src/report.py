"""Report minimo di una run (owner C): tabella delle metriche ufficiali per split e indice.

Legge `run_manifest.json` e `metrics.json` dalla cartella della run (Esperimenti §8). Una run
sintetica (fake, F-MODEL.2) è segnalata in testa: i suoi numeri non vanno mai nei risultati.
Export e report completi (confronti fra run, repliche, freeze) arrivano in settimana 3.

Uso:  python -m src.report CARTELLA_DELLA_RUN
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.contracts import INDICES

REPORT_METRICS = ("n_items", "pinball_loss", "crps", "mase", "rmse", "mae", "coverage", "interval_width")


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{path}: file della run mancante")
    return json.loads(path.read_text(encoding="utf-8"))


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.report", description="Report minimo di una run.")
    parser.add_argument("run_dir", help="cartella della run (con run_manifest.json e metrics.json)")
    args = parser.parse_args(argv)
    try:
        print(render(args.run_dir))
    except FileNotFoundError as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
