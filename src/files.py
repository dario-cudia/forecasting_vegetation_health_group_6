"""Scrittura dei file JSON del progetto, uguale per scaler, CQR e manifest."""
from __future__ import annotations

import json
import os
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
