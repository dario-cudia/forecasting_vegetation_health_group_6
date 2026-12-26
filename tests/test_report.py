"""Test del report minimo delle run (src/report.py), owner C.

Il report legge `run_manifest.json` e `metrics.json` di una cartella di run e mostra una tabella
per split e indice. Provato sulla run finta F-MODEL.2 prima delle run vere.
"""
import json
import math
from pathlib import Path

import pytest

from src.report import REPORT_METRICS, main, render, summary_table

FAKE_RUN = Path(__file__).parent / "fixtures" / "fake_run"


def index_metrics(pinball, mase):
    return {"n_items": 9, "pinball_loss": pinball, "crps": 0.03, "mase": mase, "rmse": 0.05,
            "mae": 0.04, "coverage": 0.8, "interval_width": 0.1}


def write_run(folder, synthetic, mase_evi=0.9):
    folder.mkdir(parents=True)
    metrics = {
        split: {
            "NDVI": index_metrics(0.011 + i, 0.95),
            "GNDVI": index_metrics(0.012 + i, 0.97),
            "EVI": index_metrics(0.013 + i, mase_evi),
            "selection_metric": 0.012 + i,
        }
        for i, split in enumerate(("val_spatial", "val_temporal"))
    }
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    manifest = {"run_id": "e0a_seed42", "experiment_id": "E0a", "seed": 42, "best_epoch": None,
                "status": "completed", "synthetic": synthetic}
    (folder / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def test_table_has_one_row_per_split_and_index(tmp_path):
    table = summary_table(write_run(tmp_path / "run", synthetic=False))
    assert list(table.index) == [
        ("val_spatial", "NDVI"), ("val_spatial", "GNDVI"), ("val_spatial", "EVI"),
        ("val_temporal", "NDVI"), ("val_temporal", "GNDVI"), ("val_temporal", "EVI"),
    ]
    assert list(table.columns) == list(REPORT_METRICS)


def test_values_come_from_metrics_json(tmp_path):
    table = summary_table(write_run(tmp_path / "run", synthetic=False))
    assert table.loc[("val_spatial", "GNDVI"), "pinball_loss"] == pytest.approx(0.012)
    assert table.loc[("val_temporal", "EVI"), "pinball_loss"] == pytest.approx(1.013)
    assert table.loc[("val_spatial", "NDVI"), "mase"] == pytest.approx(0.95)


def test_unmeasured_value_shows_as_nan(tmp_path):
    # metrics.json scrive null per i valori non misurati (es. MASE con denominatore zero).
    table = summary_table(write_run(tmp_path / "run", synthetic=False, mase_evi=None))
    assert math.isnan(table.loc[("val_spatial", "EVI"), "mase"])


def test_synthetic_run_is_flagged(tmp_path):
    assert "SINTETICA" in render(write_run(tmp_path / "fake", synthetic=True))
    assert "SINTETICA" not in render(write_run(tmp_path / "real", synthetic=False))


def test_render_shows_run_and_selection_metric(tmp_path):
    text = render(write_run(tmp_path / "run", synthetic=False))
    assert "e0a_seed42" in text
    assert "0.012000" in text  # selection_metric di val_spatial


def test_works_on_the_fake_run_fixture(capsys):
    assert main([str(FAKE_RUN)]) == 0
    out = capsys.readouterr().out
    assert "fake_run_seed0" in out
    assert "SINTETICA" in out
    assert len(summary_table(FAKE_RUN)) == 6


def test_missing_run_folder_is_an_error(tmp_path, capsys):
    assert main([str(tmp_path / "nope")]) == 2
    assert "run_manifest.json" in capsys.readouterr().err
