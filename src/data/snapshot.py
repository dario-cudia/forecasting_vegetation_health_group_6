"""Snapshot reale v0: circa 1.000 finestre dei soli tile di fit, per debug (owner A).

Serve per overfit, smoke ed E0a senza `DATA/` completa. Contiene dati veri ma nessun suo numero entra nelle
tabelle. Va in `runs/snapshots/real_v0/`, fuori da git, da passare a mano nell'archivio condiviso:

    samples.pt    lista di campioni, da dare a `DataLoader(torch.load(path), collate_fn=collate)`
    targets.csv   le stesse finestre nel formato di `targets_table`, per E0a
    scaler.json   lo scaler del fit con cui sono normalizzate
    info.json     hash di split, scaler e finestre

Uso:  python -m src.data.snapshot --out runs/snapshots/real_v0
"""
from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import Config, load_config, resolve_path
from src.contracts import ContractError
from src.data.dataset import VegetationDataset, read_areas
from src.data.scaling import load_scaler
from src.data.schema import TRAIN_FOLDER, TRAIN_SPLIT
from src.data.split import load_splits, subset_ids, tile_of
from src.evaluate import targets_table
from src.files import hash_ids, hash_split, sha256_file, write_json

WINDOWS_PER_TILE = 77  # 13 tile × 77 = 1.001
SEED = 42


def snapshot_ids(splits: Mapping, per_tile: int = WINDOWS_PER_TILE, seed: int = SEED) -> list[str]:
    """Lo stesso numero di finestre di fit per tile (meno se il tile ne ha meno), estratte con il seed."""
    rng = np.random.default_rng(seed)
    by_tile: dict[str, list[str]] = {}
    for sample_id in subset_ids(splits, "fit"):
        by_tile.setdefault(tile_of(sample_id), []).append(sample_id)
    picked = []
    for tile in sorted(by_tile):
        ids = by_tile[tile]
        rows = np.sort(rng.choice(len(ids), size=min(per_tile, len(ids)), replace=False))
        picked += [ids[i] for i in rows]
    return picked


def write_snapshot(out: str | Path, cfg: Config) -> dict:
    out = Path(out)
    splits = load_splits(resolve_path(cfg.paths.splits))
    split_hash, scaler_path = hash_split(splits), resolve_path(cfg.paths.scaler)
    scaler = load_scaler(scaler_path, split_hash=split_hash, fit_ids_hash=hash_ids(subset_ids(splits, "fit")))

    ids = snapshot_ids(splits)
    areas = list(read_areas(resolve_path(cfg.paths.data_root) / TRAIN_FOLDER, ids))
    dataset = VegetationDataset(areas, scaler, ids=ids)
    targets = pd.concat([targets_table(a, TRAIN_SPLIT) for a in areas])
    targets = targets[targets["sample_id"].isin(set(ids))]

    out.mkdir(parents=True, exist_ok=True)
    # clone(): altrimenti ogni campione salverebbe tutto il tensore di cui è una fetta.
    samples = [{k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in dataset[i].items()}
               for i in range(len(dataset))]
    torch.save(samples, out / "samples.pt")
    targets.to_csv(out / "targets.csv", index=False, lineterminator="\n")
    shutil.copyfile(scaler_path, out / "scaler.json")
    info = {"purpose": "debug, overfit e smoke: nessun numero va nelle tabelle", "n_windows": len(ids),
            "tiles": sorted({tile_of(s) for s in ids}), "seed": SEED, "split_hash": split_hash,
            "scaler_sha256": sha256_file(scaler_path), "ids_hash": hash_ids(ids)}
    write_json(out / "info.json", info)
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.data.snapshot", description="Snapshot reale v0.")
    parser.add_argument("--out", default="runs/snapshots/real_v0")
    args = parser.parse_args(argv)
    try:
        info = write_snapshot(args.out, load_config())
    except (ContractError, OSError) as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 2
    print(f"{args.out}: {info['n_windows']} finestre di {len(info['tiles'])} tile")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
