from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import re
import sys
import types
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"
BASE_CONFIG = CONFIG_DIR / "base.yaml"

EXTENDS_KEY = "extends"
# Input vietati dal protocollo: rifiutati come chiave o come valore in qualunque punto della config.
FORBIDDEN_INPUTS = frozenset({"future_noise"})

# Valori ammessi. Si estendono qui, insieme a docs/protocol_decisions.md.
DATA_SOURCES = ("real", "synthetic")
SPLIT_OPTIONS = ("a", "b", "c")
TEMPORAL_POLICIES = ("strict_nonoverlap",)
FEATURE_SCALERS = ("standardization", "standardization_arcsinh")
TARGET_SCALERS = ("standardization",)
MISSING_FILLS = ("zero",)
METRICS_IMPLEMENTATIONS = ("official",)
CONTRACT_QUANTILES = (0.1, 0.5, 0.9)

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ConfigError(ValueError):
    """La configurazione non è valida: chiave sconosciuta o mancante, tipo o valore errato."""


# ---------------------------------------------------------------------------
# Schema: una dataclass per sezione, stessi nomi e ordine di configs/base.yaml.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DataConfig:
    source: str


@dataclass(frozen=True)
class PathsConfig:
    data_root: str
    splits: str
    scaler: str
    runs: str


@dataclass(frozen=True)
class QuotasConfig:
    fit: float
    val: float
    cal: float


@dataclass(frozen=True)
class SplitConfig:
    tile_list: str
    option: str
    seed: int
    quotas: QuotasConfig
    force_fit_min_share: float
    temporal_cutoff: str
    temporal_policy: str


@dataclass(frozen=True)
class PreprocessingConfig:
    weather_scaler: str
    vegetation_scaler: str
    target_scaler: str
    eps: float
    missing_fill: str
    use_past_clouds: bool
    use_future_clouds: bool


@dataclass(frozen=True)
class ModelConfig:
    name: str
    use_future_weather: bool
    scales: tuple[int, ...]
    veg_hidden: int
    gru_hidden: int
    horizon_dim: int
    shared_hidden: int
    dropout: float
    fusion: str
    residual: bool
    lateral: bool


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int
    max_epochs: int
    patience: int
    lr: float
    weight_decay: float
    grad_clip: float | None
    seed: int
    early_stop_metric: str


@dataclass(frozen=True)
class MetricsConfig:
    implementation: str
    target_threshold: float | None
    quantiles: tuple[float, ...]


@dataclass(frozen=True)
class Config:
    protocol_version: int
    data: DataConfig
    paths: PathsConfig
    split: SplitConfig
    preprocessing: PreprocessingConfig
    model: ModelConfig
    train: TrainConfig
    metrics: MetricsConfig


# ---------------------------------------------------------------------------
# Lettura, extends, merge e override
# ---------------------------------------------------------------------------
def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except FileNotFoundError:
        raise ConfigError(f"file di configurazione non trovato: {path}") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: YAML non valido: {exc}") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: atteso un dizionario YAML, trovato {type(data).__name__}")
    return data


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Fonde `override` su `base` senza modificarli: dizionari ricorsivi, il resto sostituito."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_raw(path: str | Path, _seen: frozenset[Path] = frozenset()) -> dict[str, Any]:
    """Legge un YAML risolvendo la catena di `extends`; restituisce il dizionario fuso."""
    path = Path(path).resolve()
    if path in _seen:
        raise ConfigError(f"extends circolare su {path}")
    data = _read_yaml(path)
    parent = data.pop(EXTENDS_KEY, None)
    if parent is None:
        return data
    if not isinstance(parent, str) or not parent:
        raise ConfigError(f"{path}: '{EXTENDS_KEY}' deve essere il path di un file YAML")
    base = load_raw(path.parent / parent, _seen | {path})
    return deep_merge(base, data)


def apply_overrides(raw: Mapping[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """Applica override `sezione.chiave=valore`; il valore è letto come YAML (es. `train.lr=0.0005`)."""
    out = copy.deepcopy(dict(raw))
    for item in overrides:
        key, sep, text = item.partition("=")
        parts = key.strip().split(".")
        if not sep or not all(parts):
            raise ConfigError(f"override non valido {item!r}: atteso 'sezione.chiave=valore'")
        node = out
        for part in parts[:-1]:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise ConfigError(f"override {item!r}: '{part}' non è una sezione")
            node = child
        try:
            node[parts[-1]] = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigError(f"override {item!r}: valore YAML non valido: {exc}") from None
    return out


def _check_forbidden(node: Any, where: str = "") -> None:
    if isinstance(node, Mapping):
        for key, value in node.items():
            here = f"{where}.{key}" if where else str(key)
            if key in FORBIDDEN_INPUTS:
                raise ConfigError(f"{here}: input vietato dal protocollo")
            _check_forbidden(value, here)
    elif isinstance(node, (list, tuple)):
        for i, value in enumerate(node):
            _check_forbidden(value, f"{where}[{i}]")
    elif isinstance(node, str) and node in FORBIDDEN_INPUTS:
        raise ConfigError(f"{where}: input vietato dal protocollo ({node!r})")


# ---------------------------------------------------------------------------
# Costruzione tipizzata: chiavi esatte e tipi controllati
# ---------------------------------------------------------------------------
def _coerce(value: Any, tp: Any, where: str) -> Any:
    origin = get_origin(tp)
    if origin in (Union, types.UnionType):
        args = get_args(tp)
        if value is None and type(None) in args:
            return None
        (inner,) = [a for a in args if a is not type(None)]
        return _coerce(value, inner, where)
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}: attesa una lista, trovato {type(value).__name__}")
        (item_tp, _ellipsis) = get_args(tp)
        return tuple(_coerce(v, item_tp, f"{where}[{i}]") for i, v in enumerate(value))
    if is_dataclass(tp):
        return _build(tp, value, where)
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: atteso true/false, trovato {value!r}")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: atteso un intero, trovato {value!r}")
        return value
    if tp is float:
        # PyYAML legge '1e-5' (senza punto) come stringa: si accetta se è un numero.
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                pass
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: atteso un numero, trovato {value!r}")
        return float(value)
    if tp is str:
        if isinstance(value, dt.date):  # data YAML senza apici
            return value.isoformat()
        if not isinstance(value, str):
            raise ConfigError(f"{where}: attesa una stringa, trovato {value!r}")
        return value
    raise TypeError(f"{where}: tipo {tp!r} non gestito dallo schema")  # errore di programmazione


def _build(cls: type, data: Any, where: str) -> Any:
    label = where or "config"
    if not isinstance(data, Mapping):
        raise ConfigError(f"{label}: attesa una sezione (dizionario), trovato {type(data).__name__}")
    hints = get_type_hints(cls)
    names = [f.name for f in fields(cls)]
    unknown = sorted(set(map(str, data)) - set(names))
    if unknown:
        raise ConfigError(f"{label}: chiavi sconosciute {unknown}; ammesse {names}")
    missing = [n for n in names if n not in data]
    if missing:
        raise ConfigError(f"{label}: chiavi mancanti {missing}")
    kwargs = {n: _coerce(data[n], hints[n], f"{where}.{n}" if where else n) for n in names}
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# Validazione dei valori
# ---------------------------------------------------------------------------
def _is_absolute(p: str) -> bool:
    return PurePosixPath(p).is_absolute() or PureWindowsPath(p).is_absolute() or bool(PureWindowsPath(p).drive)


def validate(cfg: Config) -> None:
    """Controlla i valori; solleva ConfigError con l'elenco di tutti i problemi trovati."""
    errors: list[str] = []

    def check(ok: bool, msg: str) -> None:
        if not ok:
            errors.append(msg)

    def one_of(value: str, allowed: tuple[str, ...], where: str) -> None:
        check(value in allowed, f"{where}: {value!r} non ammesso, attesi {allowed}")

    check(cfg.protocol_version >= 1, "protocol_version: deve essere >= 1")
    one_of(cfg.data.source, DATA_SOURCES, "data.source")

    path_fields = {f"paths.{f.name}": getattr(cfg.paths, f.name) for f in fields(PathsConfig)}
    path_fields["split.tile_list"] = cfg.split.tile_list
    for where, p in path_fields.items():
        check(bool(p), f"{where}: path vuoto")
        check(not _is_absolute(p), f"{where}: path assoluto {p!r}, usare un path relativo alla repo")

    s = cfg.split
    one_of(s.option, SPLIT_OPTIONS, "split.option")
    check(s.seed >= 0, "split.seed: deve essere >= 0")
    q = s.quotas
    check(q.fit > 0 and q.val > 0 and q.cal >= 0, "split.quotas: fit e val > 0, cal >= 0")
    total = q.fit + q.val + q.cal
    check(abs(total - 1.0) < 1e-9, f"split.quotas: la somma è {total:.6g}, attesa 1")
    check(0.0 <= s.force_fit_min_share <= 1.0, "split.force_fit_min_share: deve stare in [0, 1]")
    try:
        ok_date = bool(_ISO_DATE.match(s.temporal_cutoff)) and bool(dt.date.fromisoformat(s.temporal_cutoff))
    except ValueError:
        ok_date = False
    check(ok_date, f"split.temporal_cutoff: {s.temporal_cutoff!r}, attesa data ISO YYYY-MM-DD")
    one_of(s.temporal_policy, TEMPORAL_POLICIES, "split.temporal_policy")

    p = cfg.preprocessing
    one_of(p.weather_scaler, FEATURE_SCALERS, "preprocessing.weather_scaler")
    one_of(p.vegetation_scaler, FEATURE_SCALERS, "preprocessing.vegetation_scaler")
    one_of(p.target_scaler, TARGET_SCALERS, "preprocessing.target_scaler")
    check(p.eps > 0, "preprocessing.eps: deve essere > 0")
    one_of(p.missing_fill, MISSING_FILLS, "preprocessing.missing_fill")
    check(not p.use_future_clouds, "preprocessing.use_future_clouds: input vietato dal protocollo, deve essere false")

    m = cfg.model
    check(bool(m.name.strip()), "model.name: vuoto")
    check(len(m.scales) > 0 and all(k > 0 for k in m.scales), "model.scales: servono interi > 0")
    increasing = all(b > a for a, b in zip(m.scales, m.scales[1:], strict=False))
    check(increasing, "model.scales: devono essere strettamente crescenti")
    for name in ("veg_hidden", "gru_hidden", "horizon_dim", "shared_hidden"):
        check(getattr(m, name) > 0, f"model.{name}: deve essere > 0")
    check(0.0 <= m.dropout < 1.0, "model.dropout: deve stare in [0, 1)")
    check(bool(m.fusion.strip()), "model.fusion: vuoto")

    t = cfg.train
    check(t.batch_size > 0, "train.batch_size: deve essere > 0")
    check(t.max_epochs > 0, "train.max_epochs: deve essere > 0")
    check(t.patience > 0, "train.patience: deve essere > 0")
    check(t.lr > 0, "train.lr: deve essere > 0")
    check(t.weight_decay >= 0, "train.weight_decay: deve essere >= 0")
    check(t.grad_clip is None or t.grad_clip > 0, "train.grad_clip: deve essere > 0 oppure null")
    check(t.seed >= 0, "train.seed: deve essere >= 0")
    check(bool(t.early_stop_metric.strip()), "train.early_stop_metric: vuoto")

    mt = cfg.metrics
    one_of(mt.implementation, METRICS_IMPLEMENTATIONS, "metrics.implementation")
    check(mt.target_threshold is None or mt.target_threshold > 0,
          "metrics.target_threshold: deve essere > 0 oppure null")
    check(mt.quantiles == CONTRACT_QUANTILES,
          f"metrics.quantiles: {list(mt.quantiles)}, il contratto fissa {list(CONTRACT_QUANTILES)}")

    if errors:
        raise ConfigError("configurazione non valida:\n- " + "\n- ".join(errors))


# ---------------------------------------------------------------------------
# API pubblica
# ---------------------------------------------------------------------------
def config_from_dict(raw: Mapping[str, Any]) -> Config:
    """Costruisce e valida una Config da un dizionario già fuso (senza `extends`)."""
    if EXTENDS_KEY in raw:
        raise ConfigError(f"'{EXTENDS_KEY}' va risolto con load_config/load_raw prima della costruzione")
    _check_forbidden(raw)
    cfg = _build(Config, raw, "")
    validate(cfg)
    return cfg


def load_config(path: str | Path = BASE_CONFIG, overrides: Iterable[str] = ()) -> Config:
    """Carica un YAML (con eventuale catena di `extends`), applica gli override e valida."""
    return config_from_dict(apply_overrides(load_raw(path), overrides))


def config_to_dict(cfg: Any) -> Any:
    """Config → dizionario di tipi YAML/JSON semplici (tuple → liste), nell'ordine dello schema."""
    if is_dataclass(cfg):
        return {f.name: config_to_dict(getattr(cfg, f.name)) for f in fields(cfg)}
    if isinstance(cfg, (list, tuple)):
        return [config_to_dict(v) for v in cfg]
    return cfg


def dump_config(cfg: Config) -> str:
    """YAML risolto e completo: ricaricabile con load_config senza `extends`."""
    return yaml.safe_dump(config_to_dict(cfg), sort_keys=False, allow_unicode=True)


def config_hash(cfg: Config) -> str:
    """SHA-256 della config risolta in forma canonica, da registrare nel manifest della run."""
    canonical = json.dumps(config_to_dict(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def save_resolved(cfg: Config, path: str | Path) -> Path:
    """Scrive il YAML risolto della run; crea le cartelle mancanti."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_config(cfg), encoding="utf-8")
    return path


def resolve_path(p: str | Path, root: str | Path = PROJECT_ROOT) -> Path:
    """Risolve un path della config rispetto alla radice della repo (mai path assoluti nel codice)."""
    return (Path(root) / p).resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.config", description="Stampa la configurazione risolta.")
    parser.add_argument("--config", default=str(BASE_CONFIG), help="YAML dell'esperimento (default: configs/base.yaml)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="SEZIONE.CHIAVE=VALORE",
                        help="override, ripetibile")
    parser.add_argument("--out", help="scrive qui il YAML risolto invece di stamparlo")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config, args.overrides)
    except ConfigError as exc:
        print(f"errore: {exc}", file=sys.stderr)
        return 2
    if args.out:
        print(f"{save_resolved(cfg, args.out)}  sha256={config_hash(cfg)}")
    else:
        print(f"# sha256: {config_hash(cfg)}")
        print(dump_config(cfg), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
