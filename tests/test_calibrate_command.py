"""Test del comando di calibrazione (src/calibrate.py): dalle predizioni dei seed a `cqr.json`. Roadmap §8."""
import json

import pytest

from src.calibrate import calibrate, ensemble_quantiles, fit_cqr, load_cqr, main
from src.contracts import ContractError
from src.files import hash_files, hash_split
from tests.test_calibration import ids, make_table

SEEDS = (42, 43, 44)
SPLITS = {"option": "a", "sample_ids": {"calibration": ids(make_table())}}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def add_run(root, seed, table=None, **changes):
    run_id = f"e6_seed{seed}"
    table = make_table(run_id, shift=0.01 * (seed - 42)) if table is None else table
    folder = root / "runs" / run_id
    write(folder / "run_manifest.json", {"run_id": run_id, "experiment_id": "E6", "seed": seed, "status": "completed",
                                         "synthetic": False, "split_hash": hash_split(SPLITS), **changes})
    write(folder / "model.json", seed)
    (folder / "predictions").mkdir()
    table.to_csv(folder / "predictions" / "calibration.csv", index=False)
    return folder


@pytest.fixture
def root(tmp_path):
    write(tmp_path / "splits.json", SPLITS)
    return tmp_path


@pytest.fixture
def runs(root):
    return [add_run(root, s) for s in SEEDS]


def run(root, runs, ensemble="e10a"):
    return calibrate(root / "runs" / "e10b", runs=runs, splits_path=root / "splits.json", ensemble=ensemble)


# --- coefficienti -------------------------------------------------------------------------------

def test_coefficients_are_those_of_the_ensemble(root, runs):
    run(root, runs)
    tables = [make_table(f"e6_seed{s}", shift=0.01 * (s - 42)) for s in SEEDS]
    expected = fit_cqr(ensemble_quantiles(tables, "e10a"), ids(tables[0]), split_hash=hash_split(SPLITS))
    saved = load_cqr(root / "runs" / "e10b" / "cqr.json", split_hash=hash_split(SPLITS))
    assert saved.model_run_id == "e10a"
    assert [c.k for c in saved.cells] == [c.k for c in expected.cells]
    assert [c.s for c in saved.cells] == pytest.approx([c.s for c in expected.cells], abs=1e-12)


def test_single_model_is_calibrated_without_an_ensemble(root, runs):
    # Ad es. se vince LightGBM, deterministico: l'ensemble di seed non si applica.
    cqr, _ = run(root, runs[:1], ensemble=None)
    assert cqr.model_run_id == "e6_seed42"


def test_record_identifies_the_calibrated_models(root, runs):
    run(root, runs)
    record = json.loads((root / "runs" / "e10b" / "calibration.json").read_text(encoding="utf-8"))
    assert record["base"] == "e10a"
    assert record["members"] == {f"e6_seed{s}": hash_files(folder) for s, folder in zip(SEEDS, runs, strict=True)}
    assert set(record["members"]["e6_seed42"]) == {"model.json", "run_manifest.json"}
    assert record["n_windows"] == 20


def test_record_describes_the_intervals_before_and_after(root, runs):
    _, record = run(root, runs)
    before, after = record["descriptive"]["before"], record["descriptive"]["after"]
    # Intervalli troppo stretti (±0.05 con rumore 0.1): la correzione li allarga fino a circa l'80%.
    assert before["coverage"] < 0.6
    assert after["coverage"] == pytest.approx(0.85, abs=0.06)
    assert after["width"] > before["width"]


# --- rifiuti ------------------------------------------------------------------------------------

@pytest.mark.parametrize(("changes", "match"), [
    ({"synthetic": True}, "sintetic"), ({"status": "failed"}, "failed"), ({"split_hash": "altro"}, "split_hash"),
    ({"experiment_id": "E5"}, "E5"), ({"seed": 42}, "seed"),
])
def test_unfit_member_is_rejected_and_nothing_is_written(root, runs, changes, match):
    path = runs[1] / "run_manifest.json"
    write(path, {**json.loads(path.read_text(encoding="utf-8")), **changes})
    with pytest.raises(ContractError, match=match):
        run(root, runs)
    assert not (root / "runs" / "e10b").exists()


def test_predictions_of_another_run_are_rejected(root):
    folder = add_run(root, 42, table=make_table("altra"))
    with pytest.raises(ContractError, match="altra"):
        run(root, [folder], ensemble=None)


def test_predictions_must_cover_the_calibration_windows(root):
    folder = add_run(root, 42, table=make_table("e6_seed42", n=19))
    with pytest.raises(ContractError, match="calibrazione"):
        run(root, [folder], ensemble=None)


def test_missing_predictions_are_an_error(root, runs):
    (runs[0] / "predictions" / "calibration.csv").unlink()
    with pytest.raises(FileNotFoundError, match="calibration.csv"):
        run(root, runs)


def test_splits_without_calibration_windows_are_rejected(root, runs):
    write(root / "splits.json", {"option": "a"})
    with pytest.raises(ContractError, match="sample_ids"):
        run(root, runs)


def test_existing_calibration_is_never_overwritten(root, runs):
    run(root, runs)
    before = (root / "runs" / "e10b" / "cqr.json").read_bytes()
    with pytest.raises(ContractError, match="esiste"):
        run(root, runs[:2])
    assert (root / "runs" / "e10b" / "cqr.json").read_bytes() == before


# --- comando ------------------------------------------------------------------------------------

def command(root, runs, *extra):
    return main(["--runs", *map(str, runs), "--splits", str(root / "splits.json"),
                 "--out", str(root / "runs" / "e10b"), *extra])


def test_command_prints_the_nine_corrections(root, runs, capsys):
    assert command(root, runs, "--ensemble", "e10a") == 0
    out = capsys.readouterr().out
    out.encode("cp1252")
    assert sum(name in line for line in out.splitlines() for name in (" NDVI ", " GNDVI ", " EVI ")) == 9
    assert "descrittiv" in out  # la copertura sugli stessi dati non è una verifica


def test_command_reports_errors(root, runs, capsys):
    (root / "splits.json").unlink()
    assert command(root, runs, "--ensemble", "e10a") == 2
    assert "splits.json" in capsys.readouterr().err


def test_ensemble_name_is_required_only_with_more_runs(root, runs):
    with pytest.raises(SystemExit):
        command(root, runs)
    with pytest.raises(SystemExit):
        command(root, runs[:1], "--ensemble", "e10a")
