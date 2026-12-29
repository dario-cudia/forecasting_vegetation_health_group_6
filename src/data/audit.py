"""Audit del train e manifest dei dati.

Legge tutte le aree del train, controlla ogni finestra e scrive `splits/manifest.json`: hash dei file,
conteggi prima e dopo il filtro sui 31 tile, date, valori mancanti e avvisi. Non corregge nulla.

Un errore è una regola violata da una finestra (`window_errors`) o dai metadati: il manifest si scrive lo
stesso, il comando termina con codice 1 e `src.data.split` lo rifiuta. Un avviso va solo annotato.

Uso:  python -m src.data.audit --data-root DATA --out splits/manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from src.config import load_config, resolve_path
from src.contracts import ContractError
from src.data.schema import (
    FEATURE_NAMES, TRAIN_FOLDER, VEGETATION, WEATHER, WindowArea, flatten, read_tile_list, read_windows, to_days,
    train_files, window_errors,
)
from src.data.scaling import WEATHER_FEATURES
from src.files import sha256_file, write_json
from src.metrics import TARGET_NAMES

FORMAT_VERSION = 1
METRICS_SCRIPT = Path(__file__).resolve().parents[1] / "metrics.py"
SLIDES_TRAIN_WINDOWS = 55_338  # numero riportato nelle slide, solo per annotare la differenza
MAX_EXAMPLES = 5


def sha256_text(path: str | Path) -> str:
    """SHA-256 di un file di testo senza contare i fine riga, che git cambia su Windows."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _metadata_errors(area: WindowArea, records: Sequence[Mapping], ids: Sequence[str], first, last) -> dict:
    if len(records) != len(ids):
        return {"metadata_records in numero diverso dalle finestre": list(ids[:1])}
    target_days = to_days(area.target_timestamps)
    expected = {"history_start": first, "future_start": target_days[:, 0], "future_end": last}
    errors = {}
    for key, days in expected.items():
        bad = np.flatnonzero(to_days([r[key] for r in records]) != days)
        if bad.size:
            errors[f"metadata.{key} non corrisponde alle date"] = [ids[i] for i in bad]
    return errors


def audit_area(npz_path: Path) -> tuple[dict, dict[str, list[str]], Counter]:
    """(voce del manifest, errori, conteggi degli avvisi) di un'area."""
    area = read_windows(npz_path)
    records = json.loads(npz_path.with_suffix(".json").read_text(encoding="utf-8"))["metadata_records"]
    w = flatten(area)
    errors = window_errors(w) | _metadata_errors(area, records, w.ids, w.first_day, w.last_day)

    n = len(w.ids)
    raw = np.concatenate([x for i in range(n) for x in (area.history[i], area.future[i])])
    mask = np.concatenate([x for i in range(n) for x in (area.history_mask[i], area.future_mask[i])]).astype(bool)
    wind = w.values[:, 0]
    keys = Counter((r["csv"], r["history_start"], r["future_end"]) for r in records)
    notes = Counter({
        "valori non finiti con maschera valida": int((~mask & ~np.isfinite(raw)).sum()),
        "valori finiti con maschera mancante": int((mask & np.isfinite(raw)).sum()),
        "indici presenti nel futuro (scartati)": int((~mask[w.is_future][:, VEGETATION]).sum()),
        "vento a zero con maschera valida (lasciato com'è)": int((wind == 0).sum()),
        "target mancanti": int(np.isnan(w.target).sum()),
        "target con valore assoluto maggiore di 1": int((np.abs(w.target) > 1).sum()),
        "finestre con la stessa terna (csv, history_start, future_end)": sum(c - 1 for c in keys.values()),
    })
    years = Counter(str(y) for y in w.target_days[:, 0].astype("datetime64[Y]"))
    weather_missing = w.missing[:, WEATHER]
    entry = {
        "npz_sha256": sha256_file(npz_path),
        "json_sha256": sha256_text(npz_path.with_suffix(".json")),
        "n_windows": n,
        "n_csv": len({r["csv"] for r in records}),
        "first_day": str(w.first_day.min()),
        "last_day": str(w.last_day.max()),
        "windows_by_first_target_year": dict(sorted(years.items())),
        "history_days": [int(w.history_len.min()), int(w.history_len.max())],
        "future_days": [int((w.length - w.history_len).min()), int((w.length - w.history_len).max())],
        "days": int(w.start[-1]),
        "weather_missing_days": dict(zip(WEATHER_FEATURES, weather_missing.sum(axis=0).tolist(), strict=True)),
    }
    return entry, errors, notes


def _summary(areas: Mapping[str, dict]) -> dict:
    years: Counter = Counter()
    for a in areas.values():
        years.update(a["windows_by_first_target_year"])
    days = sum(a["days"] for a in areas.values())
    missing = {f: sum(a["weather_missing_days"][f] for a in areas.values()) / days for f in WEATHER_FEATURES}
    return {
        "n_tiles": len(areas),
        "n_windows": sum(a["n_windows"] for a in areas.values()),
        "windows_by_first_target_year": dict(sorted(years.items())),
        "weather_missing_share": {f: round(v, 6) for f, v in missing.items()},
    }


def build_manifest(data_root: str | Path, tile_list: str | Path) -> dict:
    files = train_files(data_root)
    tiles = read_tile_list(tile_list)
    absent = sorted(set(tiles) - {p.stem for p in files})
    if absent:
        raise ContractError(f"tile della lista assenti dai dati: {absent}")

    areas, errors, notes = {}, {}, Counter()
    for path in files:
        entry, area_errors, area_notes = audit_area(path)
        areas[path.stem] = {"selected": path.stem in tiles, **entry}
        for rule, ids in area_errors.items():
            errors.setdefault(rule, []).extend(ids)
        notes.update(area_notes)

    selected = _summary({k: a for k, a in areas.items() if a["selected"]})
    warnings = [f"{text}: {count}" for text, count in notes.items() if count]
    if difference := SLIDES_TRAIN_WINDOWS - selected["n_windows"]:
        warnings.append(f"finestre dopo il filtro: {selected['n_windows']}, {difference} in meno delle slide "
                        f"({SLIDES_TRAIN_WINDOWS})")
    return {
        "format_version": FORMAT_VERSION,
        "folder": TRAIN_FOLDER,
        "tile_list_sha256": sha256_text(tile_list),
        "metrics_sha256": sha256_file(METRICS_SCRIPT),
        "feature_names": list(FEATURE_NAMES),
        "target_names": list(TARGET_NAMES),
        "all_tiles": _summary(areas),
        "selected_tiles": selected,
        "errors": {rule: {"n_windows": len(ids), "examples": ids[:MAX_EXAMPLES]} for rule, ids in errors.items()},
        "warnings": warnings,
        "areas": areas,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.data.audit", description="Audit del train e manifest.")
    parser.add_argument("--data-root", help="default: paths.data_root della config")
    parser.add_argument("--tile-list", help="default: split.tile_list della config")
    parser.add_argument("--out", default="splits/manifest.json")
    args = parser.parse_args(argv)
    cfg = load_config()
    try:
        manifest = build_manifest(args.data_root or resolve_path(cfg.paths.data_root),
                                  args.tile_list or resolve_path(cfg.split.tile_list))
    except (ContractError, OSError) as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 2
    path = write_json(args.out, manifest)
    for name in ("all_tiles", "selected_tiles"):
        print(f"{name}: {manifest[name]['n_tiles']} tile, {manifest[name]['n_windows']} finestre")
    for warning in manifest["warnings"]:
        print(f"avviso: {warning}")
    for rule, found in manifest["errors"].items():
        print(f"ERRORE: {rule}: {found['n_windows']} finestre, ad es. {found['examples']}", file=sys.stderr)
    print(path)
    return 1 if manifest["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
