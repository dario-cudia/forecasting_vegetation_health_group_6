"""Scelta del device e spostamento dei batch, uguale per training, inferenza e valutazione.

Il default è la GPU: `auto` prova CUDA, poi MPS (Mac), poi CPU con un avviso (Roadmap §1.1).
Chiedere `cuda` in modo esplicito fallisce se la GPU non è utilizzabile: mai un ripiego
silenzioso su CPU, che capita quando è installata la build di PyTorch senza CUDA.
"""
from __future__ import annotations

import warnings

import torch

DEVICES = ("auto", "cuda", "mps", "cpu")


def resolve_device(name: str = "auto") -> torch.device:
    if name not in DEVICES:
        raise ValueError(f"device: {name!r} non ammesso, attesi {DEVICES}")
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if name != "auto":
        if not available[name]:
            raise RuntimeError(
                f"device {name.upper()} non disponibile con PyTorch {torch.__version__}: "
                "vedi le istruzioni in requirements.txt"
            )
        return torch.device(name)
    chosen = next(d for d in ("cuda", "mps", "cpu") if available[d])
    if chosen == "cpu":
        warnings.warn("nessuna GPU utilizzabile: si usa la CPU", RuntimeWarning, stacklevel=2)
    return torch.device(chosen)


def batch_to_device(batch: dict, device: torch.device) -> dict:
    """Copia del batch con tutti i tensori su `device`; `sample_id` resta una lista di stringhe."""
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
