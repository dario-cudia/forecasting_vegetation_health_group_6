"""Freeze (owner C): scrive il manifest congelato che `src.evaluate` legge. Roadmap §8, gate G6.

Si lancia una volta, dopo refit, ensemble e CQR e prima di aprire qualunque split di test. Il manifest
elenca i modelli finali e lo SHA-256 dei file di ogni run; dopo, ogni modifica viene rifiutata.

Dalle cartelle si ricava tutto il resto: il tipo di modello dall'esperimento, il modello corretto dalla CQR
dal suo file, gli hash di dati, split e metriche dai manifest delle run. Prima di scrivere si caricano
tutti i modelli con gli stessi controlli della valutazione finale. Il codice deve essere committato.

Si congelano i file che stanno direttamente nella cartella della run (manifest, config, scaler, pesi);
le sottocartelle, come `predictions/`, no: ciò che serve a prevedere non va messo lì.

Uso:  python -m src.freeze --runs runs/e0a runs/e6_seed42 runs/e6_seed43 \\
          --ensemble e10a=e6_seed42,e6_seed43 --cqr runs/e10b --out runs/final_manifest.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from src.config import PROJECT_ROOT
from src.contracts import ContractError
from src.evaluate import (
    CQR_FILE,
    MANIFEST_VERSION,
    METRICS_SCRIPT,
    RUN_MANIFEST,
    Loader,
    load_frozen,
    sha256_file,
)
from src.files import write_json

KINDS = {"E0a": "persistence", "E0b": "lightgbm"}  # ogni altro esperimento è una rete
TARGET_THRESHOLD = 1.0  # soglia dello script ufficiale (protocol_decisions.md §5)
CODE_FOLDERS = ("src", "configs")


def code_commit(root: str | Path) -> str:
    """Commit corrente; errore se il codice o le config hanno modifiche non committate."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8")
        if done.returncode:
            raise ContractError(f"git {args[0]}: {done.stderr.strip()}")
        return done.stdout

    changed = [line[3:] for line in git("status", "--porcelain", "-uall", "--", *CODE_FOLDERS).splitlines()]
    if changed:
        raise ContractError(f"modifiche non committate {changed[:5]}: il manifest deve indicare il codice usato")
    return git("rev-parse", "HEAD").strip()


def _entry(run_id: str, kind: str, folder: Path, root: Path) -> dict:
    files = sorted(p for p in folder.iterdir() if p.is_file())
    return {
        "run_id": run_id,
        "kind": kind,
        "run_dir": Path(os.path.relpath(folder, root)).as_posix(),
        "files": {p.name: sha256_file(p) for p in files},
    }


def _read(folder: Path, name: str) -> dict:
    path = folder / name
    if not path.is_file():
        raise FileNotFoundError(f"{path}: file mancante")
    return json.loads(path.read_text(encoding="utf-8"))


def _check_members(run_id: str, members: Sequence[str], infos: Mapping[str, dict]) -> None:
    unknown = [m for m in members if m not in infos]
    if unknown:
        raise ContractError(f"{run_id}: membri {unknown} assenti dalle run da congelare")
    experiments = sorted({infos[m]["experiment_id"] for m in members})
    if len(experiments) > 1:
        raise ContractError(f"{run_id}: membri di esperimenti diversi {experiments}, serve lo stesso modello")
    seeds = [infos[m]["seed"] for m in members]
    if len(set(seeds)) < len(seeds):
        raise ContractError(f"{run_id}: seed ripetuti fra i membri {seeds}")


def freeze(
    out: str | Path,
    *,
    runs: Sequence[str | Path],
    ensembles: Mapping[str, Sequence[str]],
    cqr: Sequence[str | Path],
    commit: str,
    loaders: Mapping[str, Loader] | None = None,
) -> Path:
    """Scrive il manifest: prima le run, poi gli ensemble, poi le CQR."""
    out = Path(out)
    if out.exists():
        raise ContractError(f"{out}: esiste già. Un manifest congelato non si riscrive: usare un altro nome")
    root = out.parent

    infos, models = {}, []
    for folder in map(Path, runs):
        info = _read(folder, RUN_MANIFEST)
        infos[info["run_id"]] = info
        models.append(_entry(info["run_id"], KINDS.get(info["experiment_id"], "network"), folder, root))
    for run_id, members in ensembles.items():
        _check_members(run_id, members, infos)
        models.append({"run_id": run_id, "kind": "ensemble", "members": list(members)})
    for folder in map(Path, cqr):
        base = _read(folder, CQR_FILE)["model_run_id"]
        models.append({**_entry(folder.name, "cqr", folder, root), "base": base})

    first = next(iter(infos.values()))  # load_frozen verifica che le altre run coincidano
    manifest = {
        "format_version": MANIFEST_VERSION,
        "synthetic": False,
        "commit": commit,
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_hash": first["data_hash"],
        "split_hash": first["split_hash"],
        "metric_version": sha256_file(METRICS_SCRIPT),
        "target_threshold": TARGET_THRESHOLD,
        "models": models,
    }
    load_frozen(manifest, root, loaders)
    return write_json(out, manifest)


def _ensemble(text: str) -> tuple[str, list[str]]:
    run_id, _, members = text.partition("=")
    names = [m for m in members.split(",") if m]
    if not run_id or len(names) < 2:
        raise argparse.ArgumentTypeError(f"{text!r}: atteso NOME=RUN1,RUN2,... con almeno due membri")
    return run_id, names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.freeze", description="Congela i modelli finali.")
    parser.add_argument("--runs", nargs="+", required=True, help="cartelle delle run finali")
    parser.add_argument("--ensemble", type=_ensemble, action="append", default=[], help="NOME=RUN1,RUN2,...")
    parser.add_argument("--cqr", nargs="*", default=[], help=f"cartelle con {CQR_FILE}; il nome diventa il run_id")
    parser.add_argument("--out", default="runs/final_manifest.json")
    args = parser.parse_args(argv)
    try:
        path = freeze(args.out, runs=args.runs, ensembles=dict(args.ensemble), cqr=args.cqr,
                      commit=code_commit(PROJECT_ROOT))
    except (FileNotFoundError, ContractError) as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 2
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for model in manifest["models"]:
        print(f"  {model['run_id']:<20} {model['kind']}")
    print(f"congelati {len(manifest['models'])} modelli in {path}, commit {manifest['commit'][:7]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
