"""Test del freeze (src/freeze.py), owner C. Roadmap §8, gate G6.

Usa le run finte su disco di `test_evaluate_frozen.Frozen`: due persistenze, ensemble e CQR.
"""
import json
import subprocess

import pandas as pd
import pytest

from src import freeze as freeze_module
from src.contracts import ContractError
from src.evaluate import evaluate_frozen
from src.freeze import code_commit, freeze, main
from tests.test_evaluate_frozen import Frozen, sha, write


@pytest.fixture
def runs(tmp_path):
    return Frozen(tmp_path)


def freeze_all(frozen, **changes):
    args = {"runs": [frozen.run("s42"), frozen.run("s43")], "ensembles": {"e10a": ["s42", "s43"]},
            "cqr": [frozen.run("e10b")], "commit": "abc", **changes}
    return freeze(frozen.root / "runs" / "nuovo.json", **args)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


# --- contenuto ----------------------------------------------------------------------------------

def test_frozen_manifest_can_be_evaluated(runs):
    # Stesso risultato del manifest scritto a mano.
    result = evaluate_frozen(freeze_all(runs), runs.folder, "hidden")
    pd.testing.assert_frame_equal(result.table, runs.evaluate().table)


def test_manifest_is_the_one_expected_by_the_evaluator(runs):
    manifest = read(freeze_all(runs))
    assert manifest.pop("frozen_at")
    assert manifest == runs.data


def test_every_file_of_the_run_folder_is_frozen(runs):
    # Checkpoint, config e scaler sì; le predizioni di validazione stanno in una sottocartella e no.
    (runs.run("s42") / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    write(runs.run("s42") / "predictions" / "val.csv", [])
    files = read(freeze_all(runs, ensembles={}, cqr=[]))["models"][0]["files"]
    assert set(files) == {"config.yaml", "model.json", "run_manifest.json"}
    assert files["config.yaml"] == sha(runs.run("s42") / "config.yaml")


def test_hidden_system_files_are_not_frozen(runs):
    # macOS riscrive .DS_Store da solo: congelarlo bloccherebbe la valutazione senza motivo.
    (runs.run("s42") / ".DS_Store").write_bytes(b"macOS")
    files = read(freeze_all(runs))["models"][0]["files"]
    assert set(files) == {"model.json", "run_manifest.json"}


def test_kind_comes_from_the_experiment(runs):
    runs.edit_run("s42", experiment_id="E6")
    runs.edit_run("s43", experiment_id="E0b")
    def loader(run_dir, manifest):
        return None

    path = freeze_all(runs, ensembles={}, cqr=[], loaders={"network": loader, "lightgbm": loader})
    assert [m["kind"] for m in read(path)["models"]] == ["network", "lightgbm"]


# --- rifiuti ------------------------------------------------------------------------------------

@pytest.mark.parametrize(("changes", "match"), [
    ({"synthetic": True}, "sintetic"), ({"status": "failed"}, "failed"), ({"split_hash": "altro"}, "split_hash"),
    ({"fit_ids_hash": "altro"}, "fit_ids_hash")])
def test_unfit_run_is_rejected_and_nothing_is_written(runs, changes, match):
    runs.edit_run("s43", **changes)
    with pytest.raises(ContractError, match=match):
        freeze_all(runs)
    assert not (runs.root / "runs" / "nuovo.json").exists()


def test_run_that_does_not_declare_its_fit_windows_is_rejected(runs):
    path = runs.run("s42") / "run_manifest.json"
    info = read(path)
    del info["fit_ids_hash"]
    write(path, info)
    with pytest.raises(ContractError, match="s42.*fit_ids_hash"):
        freeze_all(runs, ensembles={}, cqr=[])


def test_model_that_cannot_be_evaluated_yet_is_rejected(runs):
    runs.edit_run("s42", experiment_id="E6")
    with pytest.raises(ContractError, match="inferenza"):
        freeze_all(runs, ensembles={}, cqr=[])


def test_existing_manifest_is_never_overwritten(runs):
    path = freeze_all(runs)
    before = path.read_bytes()
    with pytest.raises(ContractError, match="nuovo.json"):
        freeze_all(runs, commit="altro")
    assert path.read_bytes() == before


def test_ensemble_of_different_models_is_rejected(runs):
    runs.edit_run("s43", experiment_id="E0b")
    with pytest.raises(ContractError, match="E0b"):
        freeze_all(runs)


def test_ensemble_with_a_repeated_seed_is_rejected(runs):
    runs.edit_run("s43", seed=42)
    with pytest.raises(ContractError, match="seed"):
        freeze_all(runs)


def test_ensemble_with_an_unknown_member_is_rejected(runs):
    with pytest.raises(ContractError, match="s44"):
        freeze_all(runs, ensembles={"e10a": ["s42", "s44"]})


def test_cqr_without_its_model_is_rejected(runs):
    with pytest.raises(ContractError, match="e10a"):
        freeze_all(runs, ensembles={})


def test_model_changed_after_the_calibration_is_rejected(runs):
    # Stesso nome ma pesi diversi: la correzione stimata prima non vale più.
    path = runs.run("s42") / "model.json"
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ContractError, match="calibrazione.*s42"):
        freeze_all(runs)


def test_ensemble_other_than_the_calibrated_one_is_rejected(runs):
    path = runs.run("e10b") / "calibration.json"
    record = read(path)
    del record["members"]["s43"]
    write(path, record)
    with pytest.raises(ContractError, match="calibrazione.*s43"):
        freeze_all(runs)
    assert not (runs.root / "runs" / "nuovo.json").exists()


def test_missing_run_folder_is_an_error(runs):
    with pytest.raises(FileNotFoundError, match="s99"):
        freeze_all(runs, runs=[runs.run("s99")])


# --- commit del codice --------------------------------------------------------------------------

@pytest.fixture
def repo(tmp_path):
    def git(*args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=tmp_path,
                              check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    write(tmp_path / "src" / "a.py", 1)
    write(tmp_path / "configs" / "base.yaml", 1)
    write(tmp_path / "docs" / "a.md", 1)
    git("add", ".")
    git("commit", "-q", "-m", "x")
    return tmp_path, git("rev-parse", "HEAD")


def test_commit_of_a_clean_repo(repo):
    root, head = repo
    write(root / "docs" / "a.md", 2)  # fuori da src/ e configs/ non cambia i risultati
    assert code_commit(root) == head


@pytest.mark.parametrize("path", ["src/a.py", "src/nuovo.py", "configs/base.yaml"])
def test_uncommitted_code_is_rejected(repo, path):
    root, _ = repo
    write(root / path, 2)
    with pytest.raises(ContractError, match=path):
        code_commit(root)


# --- comando ------------------------------------------------------------------------------------

def command(runs, *extra):
    return main(["--runs", str(runs.run("s42")), str(runs.run("s43")), "--ensemble", "e10a=s42,s43",
                 "--cqr", str(runs.run("e10b")), "--out", str(runs.root / "runs" / "nuovo.json"), *extra])


def test_command_writes_the_manifest(runs, monkeypatch, capsys):
    monkeypatch.setattr(freeze_module, "code_commit", lambda root: "abc")
    assert command(runs) == 0
    out = capsys.readouterr().out
    out.encode("cp1252")
    assert all(name in out for name in ("s42", "s43", "e10a", "e10b"))
    assert read(runs.root / "runs" / "nuovo.json")["models"] == runs.data["models"]


def test_command_reports_errors(runs, monkeypatch, capsys):
    monkeypatch.setattr(freeze_module, "code_commit", lambda root: "abc")
    runs.edit_run("s42", synthetic=True)
    assert command(runs) == 2
    assert "sintetic" in capsys.readouterr().err


@pytest.mark.parametrize("text", ["e10a", "e10a=", "=s42,s43", "e10a=s42"])
def test_malformed_ensemble_is_rejected(runs, text):
    with pytest.raises(SystemExit):
        main(["--runs", str(runs.run("s42")), "--ensemble", text])
