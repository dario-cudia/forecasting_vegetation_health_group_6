"""Scrittura dei JSON e hash delle finestre, uguali per scaler, baseline, CQR e manifest."""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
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


def hash_ids(ids: Iterable[str]) -> str:
    """SHA-256 di un insieme di finestre ("split/area/riga"): ordine e ripetizioni non contano."""
    return hashlib.sha256("\n".join(sorted(set(ids))).encode("utf-8")).hexdigest()
