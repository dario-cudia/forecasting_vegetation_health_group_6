"""Scaler di meteo, indici storici e target (scritto da C in prestito, owner A).

Statistiche di popolazione (ddof=0, float64) stimate SOLO sulle finestre di fit e solo sui valori
non mascherati e finiti, prima di ogni riempimento (Architettura §2.2, Roadmap §3.3):

    meteo (8)            asinh((x - media) / sqrt(var + eps)), un solo scaler per storia e futuro,
                         stimato sul meteo osservato della storia
    indici storici (3)   (x - media) / sqrt(var + eps)
    target (3)           (y - media) / sqrt(var + eps); vale anche per l'ancora `last`

Fourier, maschere e flag non si trasformano. I NaN restano NaN: lo zero-fill spetta al dataset,
dopo la trasformazione e conservando la maschera. Gli `scaler.json` distribuiti con i dati non si
usano: `load_scaler` li rifiuta.

Uso tipico:

    from src.files import hash_ids, hash_split

    scaler = fit_scaler(areas, fit_ids, split_hash=hash_split(splits))
    scaler.save("runs/scaler_fit.json")
    scaler = load_scaler("runs/scaler_fit.json", split_hash=hash_split(splits), fit_ids_hash=hash_ids(fit_ids))

Lo scaler del tuning e quello del refit hanno lo stesso `split_hash`: li distingue `fit_ids_hash`.

Da riga di comando:  python -m src.data.scaling --splits splits/splits.json --out runs/scaler_fit.json
Per il refit finale: --subset refit --out runs/scaler_refit.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from src.contracts import ContractError
from src.evaluate import HISTORY_COLUMNS, Area, sample_ids
from src.files import hash_ids, write_json
from src.metrics import TARGET_NAMES

WEATHER_FEATURES = (
    "wind", "humidity", "solar_irradiance", "rainfall",
    "pressure", "avg_temperature", "min_temperature", "max_temperature",
)
FIT_SPLIT = "train"  # unico split da cui si possono stimare statistiche
LINEAR, ARCSINH = "standardization", "standardization_arcsinh"
FORMAT_VERSION = 2  # 2: aggiunto fit_ids_hash


@dataclass(frozen=True)
class GroupStats:
    names: tuple[str, ...]
    transform: str
    mean: tuple[float, ...]
    var: tuple[float, ...]
    count: tuple[int, ...]


@dataclass(frozen=True)
class Scaler:
    """Soddisfa `TargetScaler` del contratto; lavora su tensori, nel loro dtype e device."""

    weather: GroupStats
    vegetation: GroupStats
    target: GroupStats
    eps: float
    split_hash: str
    fit_ids_hash: str
    n_windows: int

    def _mean_std(self, stats: GroupStats, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        std = [math.sqrt(v + self.eps) for v in stats.var]
        return like.new_tensor(stats.mean), like.new_tensor(std)

    def _forward(self, x: torch.Tensor, stats: GroupStats) -> torch.Tensor:
        _check_axis(x, -1, stats)
        mean, std = self._mean_std(stats, x)
        z = (x - mean) / std
        return torch.asinh(z) if stats.transform == ARCSINH else z

    def transform_weather(self, x: torch.Tensor) -> torch.Tensor:
        """(...×8), nell'ordine di WEATHER_FEATURES; storia e futuro."""
        return self._forward(x, self.weather)

    def transform_vegetation(self, x: torch.Tensor) -> torch.Tensor:
        """(...×3) indici storici come feature; per l'ancora `last` usare transform_targets."""
        return self._forward(x, self.vegetation)

    def transform_targets(self, y_raw: torch.Tensor) -> torch.Tensor:
        """(...×3) target e ancora `last`."""
        return self._forward(y_raw, self.target)

    def inverse_targets(self, y: torch.Tensor) -> torch.Tensor:
        """Indice sull'ultimo asse (...×3)."""
        _check_axis(y, -1, self.target)
        mean, std = self._mean_std(self.target, y)
        return y * std + mean

    def inverse_predictions(self, pred: torch.Tensor) -> torch.Tensor:
        """Indice sul penultimo asse (...×3×Q)."""
        _check_axis(pred, -2, self.target)
        mean, std = self._mean_std(self.target, pred)
        return pred * std[:, None] + mean[:, None]

    def save(self, path: str | Path) -> Path:
        return write_json(path, {"format_version": FORMAT_VERSION, **asdict(self)})


def _check_axis(x: torch.Tensor, axis: int, stats: GroupStats) -> None:
    n = len(stats.names)
    if x.dim() < -axis or x.shape[axis] != n:
        raise ContractError(f"scaler: shape {tuple(x.shape)}, attesi {n} valori sull'asse {axis} {stats.names}")


class _Moments:
    """Conteggio, media e somma dei quadrati degli scarti per colonna, uniti area per area."""

    def __init__(self, n_cols: int) -> None:
        self.count = np.zeros(n_cols, dtype=np.int64)
        self.mean = np.zeros(n_cols)
        self.m2 = np.zeros(n_cols)

    def update(self, values: np.ndarray, valid: np.ndarray) -> None:
        for k in range(values.shape[1]):
            x = values[valid[:, k], k].astype(np.float64)
            if x.size == 0:
                continue
            mean = x.mean()
            total = self.count[k] + x.size
            delta = mean - self.mean[k]
            self.m2[k] += ((x - mean) ** 2).sum() + delta**2 * self.count[k] * x.size / total
            self.mean[k] += delta * x.size / total
            self.count[k] = total

    def stats(self, names: tuple[str, ...], transform: str) -> GroupStats:
        empty = [name for name, c in zip(names, self.count, strict=True) if c == 0]
        if empty:
            raise ContractError(f"scaler: nessun valore valido nel fit per {empty}")
        return GroupStats(
            names=names,
            transform=transform,
            mean=tuple(self.mean.tolist()),
            var=tuple((self.m2 / self.count).tolist()),
            count=tuple(self.count.tolist()),
        )


def _check_fit_ids(ids: list[str]) -> None:
    if not ids:
        raise ContractError("scaler: lista delle finestre di fit vuota")
    foreign = sorted({s.split("/", 1)[0] for s in ids} - {FIT_SPLIT})
    if foreign:
        raise ContractError(f"scaler: finestre di split vietati {foreign}, ammesso solo {FIT_SPLIT!r}")
    duplicated = [s for s, c in Counter(ids).items() if c > 1]
    if duplicated:
        raise ContractError(f"scaler: sample_id duplicati {duplicated[:5]}")


def fit_scaler(
    areas: Iterable[Area],
    fit_ids: Iterable[str],
    *,
    split_hash: str,
    eps: float = 1e-5,
    weather_transform: str = ARCSINH,
    vegetation_transform: str = LINEAR,
) -> Scaler:
    """Stima le statistiche sulle finestre `fit_ids` ("train/area/riga"); le altre si ignorano.

    `areas` può essere un generatore: si tiene in memoria un'area alla volta. Ogni finestra di fit
    deve trovarsi in una delle aree. I nomi delle trasformazioni sono quelli di `preprocessing`
    nella config; i target sono sempre lineari.
    """
    for name in (weather_transform, vegetation_transform):
        if name not in (LINEAR, ARCSINH):
            raise ValueError(f"scaler: trasformazione {name!r} non ammessa, attese {(LINEAR, ARCSINH)}")
    ids = list(fit_ids)
    _check_fit_ids(ids)

    wanted, found, seen = set(ids), set(), set()
    weather, vegetation, target = _Moments(len(WEATHER_FEATURES)), _Moments(3), _Moments(3)
    for area in areas:
        if area.name in seen:
            raise ContractError(f"scaler: area {area.name} presente due volte")
        seen.add(area.name)
        names = sample_ids(area, FIT_SPLIT)
        rows = [i for i, s in enumerate(names) if s in wanted]
        if not rows:
            continue
        found.update(names[i] for i in rows)

        history = np.concatenate([np.asarray(area.history[i]) for i in rows])
        masked = np.concatenate([np.asarray(area.history_mask[i], dtype=bool) for i in rows])
        valid = ~masked & np.isfinite(history)
        for moments, features in ((weather, WEATHER_FEATURES), (vegetation, HISTORY_COLUMNS)):
            cols = [area.feature_names.index(f) for f in features]
            moments.update(history[:, cols], valid[:, cols])

        y = area.target[rows].reshape(-1, 3)
        target.update(y, ~area.target_mask[rows].reshape(-1, 3) & np.isfinite(y))

    missing = sorted(wanted - found)
    if missing:
        raise ContractError(f"scaler: {len(missing)} finestre di fit assenti dalle aree, ad es. {missing[:5]}")
    return Scaler(
        weather=weather.stats(WEATHER_FEATURES, weather_transform),
        vegetation=vegetation.stats(HISTORY_COLUMNS, vegetation_transform),
        target=target.stats(tuple(TARGET_NAMES), LINEAR),
        eps=eps,
        split_hash=split_hash,
        fit_ids_hash=hash_ids(ids),
        n_windows=len(ids),
    )


def load_scaler(path: str | Path, *, split_hash: str, fit_ids_hash: str) -> Scaler:
    """Rilegge uno scaler e verifica split e finestre di fit.

    `fit_ids_hash` è `hash_ids()` delle finestre su cui è stato addestrato il modello che usa lo scaler.
    """
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.pop("format_version", None) != FORMAT_VERSION:
        raise ContractError(f"{path.name}: non è uno scaler di src.data.scaling in formato {FORMAT_VERSION}")
    if data["split_hash"] != split_hash:
        raise ContractError(f"{path.name}: stimato sullo split {data['split_hash']}, atteso {split_hash}")
    if data["fit_ids_hash"] != fit_ids_hash:
        raise ContractError(f"{path.name}: stimato su altre finestre di fit ({data['n_windows']}); tuning e refit?")
    groups = {
        key: GroupStats(**{k: v if k == "transform" else tuple(v) for k, v in data.pop(key).items()})
        for key in ("weather", "vegetation", "target")
    }
    return Scaler(**groups, **data)


def main(argv: list[str] | None = None) -> int:
    # Import qui: split e dataset dipendono da questo modulo.
    from src.config import load_config, resolve_path
    from src.data.dataset import read_areas
    from src.data.schema import TRAIN_FOLDER
    from src.data.split import load_splits, subset_ids
    from src.files import hash_split

    parser = argparse.ArgumentParser(prog="python -m src.data.scaling", description="Stima lo scaler sul fit.")
    parser.add_argument("--data-root", help="default: paths.data_root della config")
    parser.add_argument("--splits", default="splits/splits.json")
    parser.add_argument("--subset", choices=("fit", "refit"), default="fit")
    parser.add_argument("--out", default="runs/scaler_fit.json")
    args = parser.parse_args(argv)
    cfg = load_config()
    try:
        splits = load_splits(args.splits)
        ids = subset_ids(splits, args.subset)
        folder = Path(args.data_root or resolve_path(cfg.paths.data_root)) / TRAIN_FOLDER
        scaler = fit_scaler(
            read_areas(folder, ids), ids, split_hash=hash_split(splits), eps=cfg.preprocessing.eps,
            weather_transform=cfg.preprocessing.weather_scaler,
            vegetation_transform=cfg.preprocessing.vegetation_scaler,
        )
    except (ContractError, OSError) as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 2
    print(f"{scaler.save(args.out)}: {scaler.n_windows} finestre ({args.subset})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
