"""Seed e versioni del software per il manifest di ogni run.

"""
from __future__ import annotations

import platform
import random
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import torch

PACKAGES = ("torch", "numpy", "pandas", "scikit-learn", "lightgbm", "pyyaml")


def set_seed(seed: int) -> torch.Generator:
    """Fissa i seed di Python, NumPy e Torch (CPU e GPU).

    Restituisce un generatore con lo stesso seed da passare al `DataLoader`: così l'ordine dei batch non
    dipende da quanti numeri casuali ha già consumato il modello.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def seed_worker(worker_id: int) -> None:
    """`worker_init_fn` del DataLoader: seed di Python e NumPy derivati da quello di Torch."""
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def software_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version(), "platform": platform.platform()}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    versions["cuda"] = torch.version.cuda if torch.cuda.is_available() else None
    return versions
