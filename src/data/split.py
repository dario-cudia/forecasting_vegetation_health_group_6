"""Split interno del train, opzione (a) (owner A, Roadmap §3.2, PIANO_AZIONE protocollo punto 2).

Tile: ordinati e permutati con il seed; quelli con almeno `force_fit_min_share` delle finestre vanno nel
fit, gli altri uno alla volta al gruppo più lontano dalla propria quota. Dentro i tile di fit decide il
cutoff temporale (`strict_nonoverlap`):

    fit           l'ultimo giorno della finestra cade prima del cutoff
    val_temporal  il primo giorno della finestra cade dal cutoff in poi
    escluse       le finestre a cavallo, fuori dal tuning ma dentro il refit finale

`splits.json` (formato):

    tiles       {fit, val_spatial, calibration} -> lista di tile
    sample_ids  {fit, val_temporal, val_spatial, calibration} -> lista di "train/<area>/<riga>"
    excluded    {reason, sample_ids}
    più parametri, conteggi, hash della lista dei tile e del manifest

Si rilegge con `load_splits`; `subset_ids` dà le finestre di un subset, compreso `refit` (tutto tranne la
calibrazione). L'hash da registrare in scaler, baseline e run è `src.files.hash_split(splits)`.

Uso:  python -m src.data.split --manifest splits/manifest.json --out splits/splits.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from src.config import SplitConfig, config_to_dict, load_config, resolve_path
from src.contracts import ContractError
from src.data.audit import sha256_text
from src.data.schema import TRAIN_FOLDER, flatten, read_tile_list, read_windows
from src.files import hash_split, sha256_file, write_json

FORMAT_VERSION = 1
TILE_GROUPS = ("fit", "val_spatial", "calibration")  # l'ordine decide le parità
SUBSETS = ("fit", "val_temporal", "val_spatial", "calibration")
REFIT = "refit"


def assign_tiles(counts: Mapping[str, int], cfg: SplitConfig) -> dict[str, list[str]]:
    """Gruppo -> tile in ordine alfabetico. `counts`: finestre per tile, solo tile della lista."""
    quotas = dict(zip(TILE_GROUPS, (cfg.quotas.fit, cfg.quotas.val, cfg.quotas.cal), strict=True))
    total = sum(counts.values())
    names = sorted(counts)
    order = [names[i] for i in np.random.default_rng(cfg.seed).permutation(len(names))]
    forced = [t for t in order if counts[t] >= cfg.force_fit_min_share * total]

    groups: dict[str, list[str]] = {g: [] for g in TILE_GROUPS}
    assigned = dict.fromkeys(TILE_GROUPS, 0)
    groups["fit"] += forced
    assigned["fit"] = sum(counts[t] for t in forced)
    for tile in (t for t in order if t not in forced):
        # Con parità max() tiene il primo gruppo di TILE_GROUPS.
        group = max(TILE_GROUPS, key=lambda g: (quotas[g] * total - assigned[g]) / (quotas[g] * total))
        groups[group].append(tile)
        assigned[group] += counts[tile]
    return {g: sorted(tiles) for g, tiles in groups.items()}


def temporal_masks(first_day: np.ndarray, last_day: np.ndarray, cutoff: str) -> tuple[np.ndarray, np.ndarray]:
    """(fit, val_temporal) per finestra; chi non è in nessuno dei due è a cavallo del cutoff."""
    limit = np.datetime64(cutoff, "D")
    return last_day < limit, first_day >= limit


def build_splits(data_root: str | Path, manifest: Mapping, tile_list: str | Path, cfg: SplitConfig) -> dict:
    if cfg.option != "a":
        raise ContractError(f"split.option {cfg.option!r}: è implementata solo la (a), scelta il 06/12/2026")
    if manifest["errors"]:
        raise ContractError(f"manifest con errori, da risolvere prima dello split: {list(manifest['errors'])}")
    if manifest["tile_list_sha256"] != sha256_text(tile_list):
        raise ContractError("lista dei tile diversa da quella del manifest: rifare l'audit")

    counts = {t: manifest["areas"][t]["n_windows"] for t in read_tile_list(tile_list)}
    tiles = assign_tiles(counts, cfg)
    ids: dict[str, list[str]] = {s: [] for s in SUBSETS}
    excluded: list[str] = []
    for group in TILE_GROUPS:
        for tile in tiles[group]:
            path = Path(data_root) / TRAIN_FOLDER / f"{tile}.npz"
            if sha256_file(path) != manifest["areas"][tile]["npz_sha256"]:
                raise ContractError(f"{path.name}: contenuto diverso da quello del manifest, rifare l'audit")
            if group != "fit":
                ids[group] += [f"train/{tile}/{row}" for row in range(counts[tile])]
                continue
            w = flatten(read_windows(path))
            fit, temporal = temporal_masks(w.first_day, w.last_day, cfg.temporal_cutoff)
            for sample_id, in_fit, in_temporal in zip(w.ids, fit, temporal, strict=True):
                (ids["fit"] if in_fit else ids["val_temporal"] if in_temporal else excluded).append(sample_id)

    splits = {
        "format_version": FORMAT_VERSION,
        **{k: v for k, v in config_to_dict(cfg).items() if k != "tile_list"},
        "tile_list_sha256": manifest["tile_list_sha256"],
        "manifest_hash": hash_split(manifest),
        "counts": {s: len(ids[s]) for s in SUBSETS} | {"excluded": len(excluded)},
        "tiles": tiles,
        "sample_ids": ids,
        "excluded": {"reason": f"finestre dei tile di fit a cavallo del cutoff {cfg.temporal_cutoff}",
                     "sample_ids": excluded},
    }
    check_splits(splits)
    return splits


def tile_of(sample_id: str) -> str:
    return sample_id.split("/")[1]


def check_splits(splits: Mapping) -> None:
    """Subset non vuoti e disgiunti, tile disgiunti fra i gruppi, ogni finestra nel gruppo del suo tile."""
    if splits.get("format_version") != FORMAT_VERSION:
        raise ContractError("splits.json: formato non riconosciuto, atteso quello di src.data.split")
    tiles, ids = splits["tiles"], splits["sample_ids"]
    all_tiles = [t for g in TILE_GROUPS for t in tiles[g]]
    if len(set(all_tiles)) != len(all_tiles):
        raise ContractError("splits.json: un tile compare in più gruppi")
    all_ids = [s for name in SUBSETS for s in ids[name]] + splits["excluded"]["sample_ids"]
    if len(set(all_ids)) != len(all_ids):
        raise ContractError("splits.json: una finestra compare in più subset")
    group_of = {"val_temporal": "fit"}
    for name in SUBSETS:
        if not ids[name]:
            raise ContractError(f"splits.json: subset {name} vuoto")
        foreign = {tile_of(s) for s in ids[name]} - set(tiles[group_of.get(name, name)])
        if foreign:
            raise ContractError(f"splits.json: {name} contiene finestre di altri tile {sorted(foreign)}")


def load_splits(path: str | Path) -> dict:
    splits = json.loads(Path(path).read_text(encoding="utf-8"))
    check_splits(splits)
    return splits


def subset_ids(splits: Mapping, subset: str) -> list[str]:
    """Finestre di un subset; `refit` sono tutte quelle filtrate tranne la calibrazione."""
    if subset == REFIT:
        return [s for name in SUBSETS if name != "calibration" for s in splits["sample_ids"][name]] \
            + splits["excluded"]["sample_ids"]
    if subset not in SUBSETS:
        raise ValueError(f"subset {subset!r}, attesi {(*SUBSETS, REFIT)}")
    return list(splits["sample_ids"][subset])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.data.split", description="Split interno, opzione (a).")
    parser.add_argument("--manifest", default="splits/manifest.json")
    parser.add_argument("--data-root", help="default: paths.data_root della config")
    parser.add_argument("--seed", type=int, help="default: split.seed della config")
    parser.add_argument("--out", default="splits/splits.json")
    args = parser.parse_args(argv)
    cfg = load_config(overrides=[] if args.seed is None else [f"split.seed={args.seed}"])
    try:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        splits = build_splits(args.data_root or resolve_path(cfg.paths.data_root), manifest,
                              resolve_path(cfg.split.tile_list), cfg.split)
    except (ContractError, OSError) as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 2
    path = write_json(args.out, splits)
    for name, n in splits["counts"].items():
        print(f"{name}: {n} finestre")
    print(f"{path}  split_hash={hash_split(splits)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
