"""Test di F-MODEL.2: cartella di una run finta (src/fakes/fake_run.py), owner C.

La run finta deve avere la stessa struttura di una run vera (Esperimenti §8, Roadmap §9) e
dichiararsi sintetica, così il report la può leggere e `evaluate.py` la può rifiutare.
"""
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from src.contracts import INDICES, check_predictions
from src.fakes.fake_run import MANIFEST_FIELDS, SPLITS, write_fake_run
from src.metrics_wrapper import official_metrics, selection_metric

FIXTURE = Path(__file__).parent / "fixtures" / "fake_run"
# Le ultime cifre dei float cambiano tra piattaforme e versioni delle librerie (circa 1e-16).
RTOL, ATOL = 1e-10, 1e-12


@pytest.fixture
def run_dir(tmp_path):
    return write_fake_run(tmp_path / "run")


def read_predictions(run_dir, split):
    return pd.read_csv(run_dir / "predictions" / f"{split}.csv", dtype={"sample_id": str})


def naive_of(table):
    wide = table.pivot_table(index="sample_id", columns="index", values="last_raw", aggfunc="first")
    return wide[list(INDICES)]


def assert_json_close(got, expected, where):
    """Stessa struttura, stessi tipi e stessi valori; tolleranza solo sui float."""
    assert type(got) is type(expected), where
    if isinstance(expected, dict):
        assert list(got) == list(expected), where
        for key in expected:
            assert_json_close(got[key], expected[key], f"{where}/{key}")
    elif isinstance(expected, float):
        assert got == pytest.approx(expected, rel=RTOL, abs=ATOL), where
    else:
        assert got == expected, where


def assert_table_close(got, expected):
    """Stesse colonne, stessi tipi e stessi valori; tolleranza solo sulle colonne float."""
    assert list(got.columns) == list(expected.columns)
    # Con check_exact=False pandas applicherebbe la tolleranza anche agli interi.
    floats = expected.select_dtypes("float").columns
    pd.testing.assert_frame_equal(got.drop(columns=floats), expected.drop(columns=floats), check_exact=True)
    pd.testing.assert_frame_equal(got[floats], expected[floats], check_exact=False, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("column, value", [
    ("intero", 10**12 + 1),  # differenza relativa 1e-12: sotto RTOL, ma su un intero è un errore
    ("data", "2020-04-24"),
    ("valido", False),
    ("reale", 0.5 + 1e-6),
])
def test_table_comparison_rejects_real_differences(column, value):
    expected = pd.DataFrame({"intero": [10**12], "data": ["2020-04-23"], "valido": [True], "reale": [0.5]})
    with pytest.raises(AssertionError):
        assert_table_close(expected.assign(**{column: [value]}), expected)


def test_table_comparison_rejects_different_structure():
    expected = pd.DataFrame({"intero": [1, 2], "reale": [0.5, float("nan")]})
    for got in (
        expected[["reale", "intero"]],
        expected.drop(columns="reale"),
        expected.assign(extra=1),
        expected.head(1),
        expected.astype({"intero": float}),
        expected.fillna(0.0),
    ):
        with pytest.raises(AssertionError):
            assert_table_close(got, expected)


def test_table_comparison_accepts_float_noise():
    expected = pd.DataFrame({"intero": [10**12, 2], "reale": [0.5, float("nan")]})
    assert_table_close(expected.assign(reale=expected["reale"] + 1e-15), expected)


def test_writes_expected_files(run_dir):
    for name in ("run_manifest.json", "config.yaml", "epochs.csv", "metrics.json"):
        assert (run_dir / name).is_file(), name
    for split in SPLITS:
        assert (run_dir / "predictions" / f"{split}.csv").is_file(), split


def test_manifest_has_minimum_fields_and_is_synthetic(run_dir):
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    missing = [f for f in MANIFEST_FIELDS if f not in manifest]
    assert not missing
    assert manifest["synthetic"] is True


def test_unmeasured_values_are_null_not_zero(run_dir):
    # Esperimenti §8: valori non misurati = NA, non 0.
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["peak_memory_if_available"] is None


def test_predictions_respect_contract(run_dir):
    for split in SPLITS:
        table = read_predictions(run_dir, split)
        check_predictions(table)
        assert table["sample_id"].str.startswith(f"{split}/").all()


def test_some_targets_are_missing(run_dir):
    # serve per provare che report e metriche gestiscano y_valid falso
    table = read_predictions(run_dir, SPLITS[0])
    assert (~table["y_valid"]).any()
    assert table.loc[~table["y_valid"], "y_raw"].isna().all()


def test_saved_metrics_match_official_script(run_dir):
    saved = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    for split in SPLITS:
        table = read_predictions(run_dir, split)
        expected = official_metrics(table, naive_of(table))
        for name in INDICES:
            assert saved[split][name]["pinball_loss"] == pytest.approx(expected[name]["pinball_loss"], abs=1e-9)
        assert saved[split]["selection_metric"] == pytest.approx(selection_metric(expected), abs=1e-9)


def test_manifest_pinball_matches_metrics(run_dir):
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    saved = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert manifest["val_spatial_pinball"] == pytest.approx(saved["val_spatial"]["selection_metric"])
    assert manifest["val_temporal_pinball"] == pytest.approx(saved["val_temporal"]["selection_metric"])


def test_is_deterministic(tmp_path):
    a = write_fake_run(tmp_path / "a", seed=3)
    b = write_fake_run(tmp_path / "b", seed=3)
    for rel in ("run_manifest.json", "predictions/val_spatial.csv", "metrics.json"):
        assert (a / rel).read_bytes() == (b / rel).read_bytes(), rel


def test_committed_fixture_is_up_to_date(tmp_path):
    # tests/fixtures/fake_run/ è generata da script: deve coincidere con una rigenerazione.
    # Colonne, ID, date, interi, booleani e valori mancanti esatti; float entro RTOL e ATOL.
    # Config e manifest esclusi: dipendono da configs/base.yaml, che B modifica spesso.
    fresh = write_fake_run(tmp_path / "fresh")
    hint = f"rigenerare con `python -m src.fakes.fake_run {FIXTURE.as_posix()}`"
    tables = ["epochs.csv"] + [f"predictions/{s}.csv" for s in SPLITS]
    for rel in tables:
        got, expected = (pd.read_csv(d / rel, dtype={"sample_id": str}) for d in (fresh, FIXTURE))
        try:
            assert_table_close(got, expected)
        except AssertionError as err:
            raise AssertionError(f"{rel}: {hint}\n{err}") from None
    got, expected = (json.loads((d / "metrics.json").read_text(encoding="utf-8")) for d in (fresh, FIXTURE))
    assert_json_close(got, expected, f"metrics.json: {hint}\n")
    for rel in [*tables, "metrics.json"]:
        assert b"\r" not in (fresh / rel).read_bytes(), f"{rel}: deve essere scritto in LF"


def test_epoch_log_has_finite_losses(run_dir):
    log = pd.read_csv(run_dir / "epochs.csv")
    assert list(log.columns) == ["epoch", "train_pinball", "val_spatial_pinball"]
    assert log["epoch"].tolist() == list(range(1, len(log) + 1))
    assert all(math.isfinite(v) for v in log["train_pinball"])
