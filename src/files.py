"""Scrittura dei JSON e hash di file, split e finestre, uguali per tutto il progetto."""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def write_json(path: str | Path, data: Any) -> Path:
    """Scrive in modo atomico (chi legge non trova mai un file a metà) e con LF su ogni sistema.

    NaN e infiniti non sono JSON valido e sollevano ValueError.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return path


def sha256_file(path: str | Path) -> str:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: file mancante")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_files(folder: str | Path) -> dict[str, str]:
    """SHA-256 dei file che stanno direttamente nella cartella, senza sottocartelle e file nascosti."""
    files = (p for p in sorted(Path(folder).iterdir()) if p.is_file() and not p.name.startswith("."))
    return {p.name: sha256_file(p) for p in files}


def hash_split(splits: Mapping[str, Any]) -> str:
    """SHA-256 del contenuto di splits.json, non dei byte: i fine riga di Windows non lo cambiano."""
    canonical = json.dumps(splits, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def hash_ids(ids: Iterable[str]) -> str:
    """SHA-256 di un insieme di finestre ("split/area/riga"): ordine e ripetizioni non contano."""
    return hashlib.sha256("\n".join(sorted(set(ids))).encode("utf-8")).hexdigest()
