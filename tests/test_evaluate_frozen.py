"""Test della valutazione finale su manifest congelato (src/evaluate.py), owner C. Roadmap §8–9.

Tutto gira su aree finte nel formato del test nascosto: nessuna metrica sugli split ufficiali.
"""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src import metrics as official_script
from src.baselines import LightGBMBaseline, PersistenceBaseline
from src.calibrate import Cqr, CqrCell
from src.config import PROJECT_ROOT
from src.contracts import INDICES, ContractError
from src import evaluate as evaluate_module
from src.evaluate import (
    OFFICIAL_SPLITS, data_fingerprint, evaluate_frozen, lightgbm_loader, main, read_split, targets_table,
)
from src.files import hash_files, hash_ids
from tests.area_files import write_area
from tests.test_baselines import make_targets

N = 4
SHARED = {"data_hash": "d", "split_hash": "s", "fit_ids_hash": hash_ids(f"train/90ZZA/{i}" for i in range(9)),
          "metric_version": hashlib.sha256(open(official_script.__file__, "rb").read()).hexdigest()}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_persistence(run_dir, manifest):
    return PersistenceBaseline.load(run_dir / "model.json", split_hash=manifest["split_hash"],
                                    fit_ids_hash=manifest["fit_ids_hash"])


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class Frozen:
    """Due persistenze diverse (come due seed), il loro ensemble e la CQR, congelati in un manifest."""

    def __init__(self, root):
        self.root, self.path = root, root / "runs" / "final_manifest.json"
        self.folder = root / "hidden"
        rng = np.random.default_rng(1)
        for area in ("45.25", "45.50"):
            last = rng.uniform(0.3, 0.7, size=(N, 3))
            mask = np.zeros((N, 3, 3), dtype=bool)
            mask[0, 1, :] = True
            write_area(self.folder, area, last[:, None, :] + rng.normal(0, 0.05, size=(N, 3, 3)), last, mask)

        for run_id, width in (("s42", 0.05), ("s43", 0.10)):
            last = np.full((9, 3), 0.5)
            y = 0.5 + np.linspace(-width, width, 9)[:, None, None] * np.ones((9, 3, 3))
            model = PersistenceBaseline().fit(make_targets(last, y, split="train"))
            model.save(self.run(run_id) / "model.json", split_hash="s")
            write(self.run(run_id) / "run_manifest.json",
                  {"run_id": run_id, "experiment_id": "E0a", "seed": int(run_id[1:]), "status": "completed",
                   "synthetic": False, **SHARED})
        cells = tuple(CqrCell(q, k, 10, 9, 0.01) for q in range(3) for k in INDICES)
        Cqr("e10a", "s", 10, cells).save(self.run("e10b") / "cqr.json")
        write(self.run("e10b") / "calibration.json",
              {"base": "e10a", "members": {r: hash_files(self.run(r)) for r in ("s42", "s43")}})

        self.data = {
            "format_version": 1, "synthetic": False, "commit": "abc", "target_threshold": 1.0, **SHARED,
            "models": [
                self.entry("s42", "persistence", "model.json", "run_manifest.json"),
                self.entry("s43", "persistence", "model.json", "run_manifest.json"),
                {"run_id": "e10a", "kind": "ensemble", "members": ["s42", "s43"]},
                {**self.entry("e10b", "cqr", "calibration.json", "cqr.json"), "base": "e10a"},
            ],
        }
        self.freeze()

    def run(self, run_id):
        return self.root / "runs" / run_id

    def entry(self, run_id, kind, *files):
        return {"run_id": run_id, "kind": kind, "run_dir": run_id,
                "files": {f: sha(self.run(run_id) / f) for f in files}}

    def freeze(self):
        write(self.path, self.data)

    def edit_run(self, run_id, /, **changes):
        """Cambia il manifest di una run e ricongela, così l'hash torna."""
        path = self.run(run_id) / "run_manifest.json"
        write(path, {**json.loads(path.read_text(encoding="utf-8")), **changes})
        position = [m["run_id"] for m in self.data["models"]].index(run_id)
        self.data["models"][position] = self.entry(run_id, "persistence", "model.json", "run_manifest.json")
        self.freeze()

    def evaluate(self, **kwargs):
        return evaluate_frozen(self.path, self.folder, "hidden", **kwargs)

    def cli(self, *extra):
        return main(["--frozen-config", str(self.path), "--split", "hidden", "--folder", str(self.folder),
                     "--out", str(self.root / "final"), "--results", str(self.root / "results"), *extra])


@pytest.fixture
def frozen(tmp_path):
    return Frozen(tmp_path)


# --- risultati ----------------------------------------------------------------------------------

def test_every_model_gets_one_row_per_index(frozen):
    table = frozen.evaluate().table
    assert list(zip(table["run_id"], table["index"], strict=True)) == [
        (r, k) for r in ("s42", "s43", "e10a", "e10b") for k in INDICES]
    assert set(table["split"]) == {"hidden"}
    assert set(table["n_items"]) == {2 * (N * 3 - 1)}  # due aree, un passo mascherato ciascuna
    np.testing.assert_allclose(table["mase"], 1.0, atol=1e-6)  # la mediana è sempre la persistenza


def test_ensemble_and_cqr_are_built_from_the_members(frozen):
    # Offset ±0.04 e ±0.08 (quantili 10/90 di 9 residui equispaziati), media ±0.06, CQR +0.01.
    width = frozen.evaluate().table.groupby("run_id")["interval_width"].first()
    assert width.to_dict() == pytest.approx({"s42": 0.08, "s43": 0.16, "e10a": 0.12, "e10b": 0.14}, abs=1e-6)


def test_predictions_carry_the_truth_of_the_split(frozen):
    truth = pd.concat([targets_table(a, "hidden") for a in read_split(frozen.folder)], ignore_index=True)
    predictions = frozen.evaluate().predictions
    assert list(predictions) == ["s42", "s43", "e10a", "e10b"]
    for run_id, table in predictions.items():
        assert set(table["run_id"]) == {run_id}
        pd.testing.assert_frame_equal(table[list(truth.columns)], truth)


def test_models_never_see_the_labels(frozen):
    seen = []

    def loader(run_dir, manifest):
        model = load_persistence(run_dir, manifest)

        def predict(windows, folder, run_id):
            seen.append(windows)
            return model.predict(windows, run_id), {}
        return predict

    frozen.evaluate(loaders={"persistence": loader})
    assert len(seen) == 2
    for windows in seen:
        assert windows["y_raw"].isna().all()
        assert not windows["y_valid"].any()


def test_row_order_of_a_model_does_not_matter(frozen):
    def loader(run_dir, manifest):
        model = load_persistence(run_dir, manifest)
        return lambda windows, folder, run_id: (model.predict(windows, run_id).sample(frac=1, random_state=0), {})

    expected = frozen.evaluate().table
    pd.testing.assert_frame_equal(frozen.evaluate(loaders={"persistence": loader}).table, expected)


def test_model_that_skips_windows_is_rejected(frozen):
    def loader(run_dir, manifest):
        model = load_persistence(run_dir, manifest)
        return lambda windows, folder, run_id: (model.predict(windows, run_id).iloc[9:], {})

    with pytest.raises(ContractError, match="hidden/45.25/0"):
        frozen.evaluate(loaders={"persistence": loader})


@pytest.mark.parametrize("column, value", [
    ("last_raw", -7.0), ("target_date", "1999-01-01"), ("horizon_days", 1)])
def test_predictions_for_other_windows_or_days_are_rejected(frozen, column, value):
    # sample_id giusto ma dati di un'altra finestra: non si corregge in silenzio, la previsione è sbagliata.
    def loader(run_dir, manifest):
        model = load_persistence(run_dir, manifest)

        def predict(windows, folder, run_id):
            table = model.predict(windows, run_id)
            table.loc[table.index[0], column] = value
            return table, {}
        return predict

    with pytest.raises(ContractError, match=f"s42.*{column}"):
        frozen.evaluate(loaders={"persistence": loader})


def test_lightgbm_runs_once_features_are_available(frozen):
    # Feature finte: una colonna con l'ultimo valore. Quelle vere sono i 136 aggregati di A.
    def features_for(folder, windows):
        rows = windows.drop_duplicates(["sample_id", "query"]).set_index(["sample_id", "query"])
        return pd.DataFrame({"last": rows["last_raw"]})

    rng = np.random.default_rng(0)
    last = rng.uniform(0.3, 0.7, size=(60, 3))
    train = make_targets(last, last[:, None, :] + rng.normal(0, 0.02, size=(60, 3, 3)), split="train")
    trees = {k: {"q10": 5, "q50": 5, "q90": 5} for k in INDICES}
    model = LightGBMBaseline(min_child_samples=5).refit(features_for(None, train), train, trees, split_hash="s")
    model.save(frozen.run("e0b") / "model.json")
    fit_ids = {"fit_ids_hash": hash_ids(train["sample_id"])}
    write(frozen.run("e0b") / "run_manifest.json",
          {"run_id": "e0b", "status": "completed", "synthetic": False, **SHARED, **fit_ids})
    frozen.data |= fit_ids
    frozen.data["models"] = [frozen.entry("e0b", "lightgbm", "model.json", "run_manifest.json")]
    frozen.freeze()

    result = frozen.evaluate(loaders={"lightgbm": lightgbm_loader(features_for)})
    assert set(result.table["run_id"]) == {"e0b"}
    assert set(result.diagnostics["e0b"]["crossing_before_sort"]) == set(INDICES)


# --- blocchi ------------------------------------------------------------------------------------

@pytest.mark.parametrize(("changes", "match"), [
    ({"synthetic": True}, "sintetic"),
    ({"status": "failed"}, "failed"),
    ({"split_hash": "altro"}, "split_hash"),
    ({"data_hash": "altro"}, "data_hash"),
    ({"metric_version": "altro"}, "metric_version"),
    ({"fit_ids_hash": "altro"}, "fit_ids_hash"),  # tuning e refit mescolati
    ({"run_id": "altra"}, "run_id"),
])
def test_run_not_fit_for_the_final_evaluation_is_rejected(frozen, changes, match):
    frozen.edit_run("s42", **changes)
    with pytest.raises(ContractError, match=match):
        frozen.evaluate()


def test_file_changed_after_the_freeze_is_rejected(frozen):
    path = frozen.run("s42") / "model.json"
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ContractError, match="model.json"):
        frozen.evaluate()


def test_tuning_model_in_a_refit_run_is_rejected(frozen):
    # La run dichiara le finestre giuste, ma model.json è quello stimato su altre.
    last = np.full((5, 3), 0.5)
    tuning = PersistenceBaseline().fit(make_targets(last, np.full((5, 3, 3), 0.5), split="train"))
    tuning.save(frozen.run("s42") / "model.json", split_hash="s")
    frozen.data["models"][0] = frozen.entry("s42", "persistence", "model.json", "run_manifest.json")
    frozen.freeze()
    with pytest.raises(ContractError, match="finestre"):
        frozen.evaluate()


def test_run_manifest_must_be_frozen_too(frozen):
    del frozen.data["models"][0]["files"]["run_manifest.json"]
    frozen.freeze()
    with pytest.raises(ContractError, match="run_manifest.json"):
        frozen.evaluate()


@pytest.mark.parametrize("run_id, name", [("s42", "model.json"), ("e10b", "note.json")])
def test_every_file_of_the_run_folder_must_be_frozen(frozen, run_id, name):
    # Un file fuori dal manifest può cambiare dopo il freeze senza che nessun hash se ne accorga.
    path = frozen.run(run_id) / name
    path.write_text(path.read_text(encoding="utf-8") if path.exists() else "{}", encoding="utf-8")
    for entry in frozen.data["models"]:
        if entry["run_id"] == run_id:
            entry["files"].pop(name, None)
    frozen.freeze()
    with pytest.raises(ContractError, match=name):
        frozen.evaluate()


def test_hidden_system_files_do_not_block_the_evaluation(frozen):
    (frozen.run("s42") / ".DS_Store").write_bytes(b"macOS")
    assert len(frozen.evaluate().table) == 12


@pytest.mark.parametrize(("field", "value", "match"), [
    ("synthetic", True, "sintetic"),
    ("metric_version", "altro", "metrics.py"),
    ("format_version", 99, "manifest"),
    ("models", [], "modelli"),
])
def test_invalid_final_manifest_is_rejected(frozen, field, value, match):
    frozen.data[field] = value
    frozen.freeze()
    with pytest.raises(ContractError, match=match):
        frozen.evaluate()


def test_missing_manifest_field_is_rejected(frozen):
    del frozen.data["split_hash"]
    frozen.freeze()
    with pytest.raises(ContractError, match="split_hash"):
        frozen.evaluate()


@pytest.mark.parametrize(("kind", "match"), [
    ("lightgbm", "aggregati"), ("network", "inferenza"), ("dummy_persistence", "dummy_persistence")])
def test_kinds_without_a_loader_stop_before_reading_the_split(frozen, kind, match):
    frozen.data["models"][0]["kind"] = kind
    frozen.freeze()
    with pytest.raises(ContractError, match=match):
        evaluate_frozen(frozen.path, frozen.root / "cartella_mai_letta", "hidden")


def test_members_must_come_before_the_ensemble(frozen):
    frozen.data["models"].reverse()
    frozen.freeze()
    with pytest.raises(ContractError, match="e10a"):
        frozen.evaluate()


@pytest.mark.parametrize(("base", "s", "match"), [("s42", 0.01, "s42"), ("e10a", None, "non disponibile")])
def test_unusable_cqr_stops_before_reading_the_split(frozen, base, s, match):
    # Coefficienti stimati su un altro modello, oppure con troppo pochi dati.
    cells = tuple(CqrCell(q, k, 10, 9, s) for q in range(3) for k in INDICES)
    Cqr(base, "s", 10, cells).save(frozen.run("e10b") / "cqr.json")
    frozen.data["models"][3] = {**frozen.entry("e10b", "cqr", "calibration.json", "cqr.json"), "base": "e10a"}
    frozen.freeze()
    with pytest.raises(ContractError, match=match):
        evaluate_frozen(frozen.path, frozen.root / "cartella_mai_letta", "hidden")


def test_cqr_calibrated_on_a_synthetic_run_is_rejected(frozen):
    # La CQR è stata stimata quando s42 era finta; poi s42 è stata sostituita con la run vera.
    run = frozen.run("s42") / "run_manifest.json"
    real = run.read_text(encoding="utf-8")
    write(run, {**json.loads(real), "synthetic": True})
    write(frozen.run("e10b") / "calibration.json",
          {"base": "e10a", "members": {r: hash_files(frozen.run(r)) for r in ("s42", "s43")}})
    run.write_text(real, encoding="utf-8")
    frozen.data["models"][3] = {**frozen.entry("e10b", "cqr", "calibration.json", "cqr.json"), "base": "e10a"}
    frozen.freeze()
    with pytest.raises(ContractError, match="calibrazione.*s42"):
        frozen.evaluate()


def test_cqr_without_the_calibration_record_is_rejected(frozen):
    (frozen.run("e10b") / "calibration.json").unlink()
    frozen.data["models"][3] = {**frozen.entry("e10b", "cqr", "cqr.json"), "base": "e10a"}
    frozen.freeze()
    with pytest.raises(ContractError, match="calibration.json"):
        frozen.evaluate()


def test_repeated_run_id_is_rejected(frozen):
    frozen.data["models"].insert(1, frozen.data["models"][0])
    frozen.freeze()
    with pytest.raises(ContractError, match="s42"):
        frozen.evaluate()


def test_run_ids_differing_only_by_case_are_rejected(frozen):
    # Su Windows e macOS S42.csv sovrascriverebbe s42.csv.
    frozen.data["models"].insert(1, {**frozen.data["models"][0], "run_id": "S42"})
    run = json.loads((frozen.run("s42") / "run_manifest.json").read_text(encoding="utf-8"))
    write(frozen.root / "runs" / "altra" / "run_manifest.json", {**run, "run_id": "S42"})
    (frozen.root / "runs" / "altra" / "model.json").write_bytes((frozen.run("s42") / "model.json").read_bytes())
    entry = frozen.entry("altra", "persistence", "model.json", "run_manifest.json")
    frozen.data["models"][1] = {**entry, "run_id": "S42"}
    frozen.freeze()
    with pytest.raises(ContractError, match="S42.*s42"):
        frozen.evaluate()


def test_run_id_that_is_not_a_file_name_is_rejected(frozen):
    frozen.data["models"][2]["run_id"] = "../e10a"
    frozen.freeze()
    with pytest.raises(ContractError, match="run_id"):
        frozen.evaluate()


def test_absolute_paths_are_rejected(frozen):
    frozen.data["models"][0]["run_dir"] = str(frozen.run("s42").resolve())
    frozen.freeze()
    with pytest.raises(ContractError, match="relativo"):
        frozen.evaluate()


def test_empty_split_folder_is_an_error(frozen):
    with pytest.raises(FileNotFoundError, match="vuota"):
        evaluate_frozen(frozen.path, frozen.root / "vuota", "hidden")


# --- comando ------------------------------------------------------------------------------------

def test_command_writes_table_predictions_and_record(frozen, capsys):
    assert frozen.cli() == 0
    out = frozen.root / "final" / "hidden"
    table = pd.read_csv(out / "table.csv")
    assert len(table) == 12
    assert (frozen.root / "results" / "final_hidden.csv").read_bytes() == (out / "table.csv").read_bytes()
    assert sorted(p.stem for p in (out / "predictions").iterdir()) == ["e10a", "e10b", "s42", "s43"]
    record = json.loads((out / "evaluation.json").read_text(encoding="utf-8"))
    assert record["manifest_sha256"] == sha(frozen.path)
    assert (record["split"], record["n_windows"], record["commit"]) == ("hidden", 2 * N, "abc")
    assert record["diagnostics"]["e10b"] == {"cqr_projected": 0.0}
    capsys.readouterr().out.encode("cp1252")  # stampabile su una console Windows


def test_a_split_is_evaluated_only_once(frozen, capsys):
    assert frozen.cli() == 0
    before = (frozen.root / "final" / "hidden" / "evaluation.json").read_bytes()
    assert frozen.cli() == 2
    assert "una sola volta" in capsys.readouterr().err
    assert (frozen.root / "final" / "hidden" / "evaluation.json").read_bytes() == before


def test_split_evaluated_on_another_clone_is_not_repeated(frozen, capsys):
    # runs/ non è versionata: su un altro clone c'è solo la tabella committata in results/.
    summary = frozen.root / "results" / "final_hidden.csv"
    summary.parent.mkdir()
    summary.write_text("tabella committata", encoding="utf-8")
    assert frozen.cli() == 2
    err = capsys.readouterr().err
    assert "una sola volta" in err and "final_hidden.csv" in err
    assert summary.read_text(encoding="utf-8") == "tabella committata"
    assert not (frozen.root / "final").exists()


def test_nothing_is_written_when_the_evaluation_fails(frozen, capsys):
    frozen.edit_run("s42", synthetic=True)
    assert frozen.cli() == 2
    assert "sintetic" in capsys.readouterr().err
    assert not (frozen.root / "results").exists()
    assert not (frozen.root / "final" / "hidden").exists()


def test_official_split_must_be_complete(frozen, capsys):
    # Cartella con il nome dello split ID ma 8 finestre invece di 3336: download a metà o release diversa.
    frozen.folder.rename(frozen.root / "val_chopped_multi_output_clear_sky")
    code = main(["--frozen-config", str(frozen.path), "--split", "id", "--data-root", str(frozen.root),
                 "--out", str(frozen.root / "final"), "--results", str(frozen.root / "results")])
    assert code == 2
    assert "3336" in capsys.readouterr().err


def official(frozen, monkeypatch, fingerprint):
    """Fa passare le aree finte per lo split ID, con l'impronta attesa `fingerprint`."""
    monkeypatch.setitem(evaluate_module.OFFICIAL_SPLITS, "id", (frozen.folder.name, 2 * N, fingerprint))
    return main(["--frozen-config", str(frozen.path), "--split", "id", "--data-root", str(frozen.root),
                 "--out", str(frozen.root / "final"), "--results", str(frozen.root / "results")])


def test_official_split_must_be_the_release(frozen, monkeypatch, capsys):
    # Stesso numero di finestre, un valore diverso: file corrotto o altra versione dei dati.
    expected = data_fingerprint(frozen.folder)
    rng = np.random.default_rng(5)
    write_area(frozen.folder, "45.50", rng.uniform(0.3, 0.7, size=(N, 3, 3)), rng.uniform(0.3, 0.7, size=(N, 3)))
    assert official(frozen, monkeypatch, expected) == 2
    assert "release" in capsys.readouterr().err
    assert not (frozen.root / "results").exists()


def test_official_split_of_the_release_is_evaluated(frozen, monkeypatch):
    expected = data_fingerprint(frozen.folder)
    assert official(frozen, monkeypatch, expected) == 0


def test_record_identifies_the_evaluated_data(frozen):
    # Per il test nascosto non c'è un'impronta attesa: resta scritto su quali file si è valutato.
    assert frozen.cli() == 0
    record = json.loads((frozen.root / "final" / "hidden" / "evaluation.json").read_text(encoding="utf-8"))
    assert record["data_fingerprint"] == data_fingerprint(frozen.folder)


def test_fingerprint_does_not_depend_on_line_endings(frozen):
    # git può convertire i .json in CRLF su Windows: i dati sono gli stessi.
    before = data_fingerprint(frozen.folder)
    path = frozen.folder / "45.25.json"
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert data_fingerprint(frozen.folder) == before


@pytest.mark.parametrize("split", list(OFFICIAL_SPLITS))
def test_local_official_data_are_the_release(split):
    # Solo i byte dei file, nessuna metrica.
    name, _, expected = OFFICIAL_SPLITS[split]
    folder = PROJECT_ROOT / "DATA" / name
    if not folder.is_dir():
        pytest.skip("DATA/ assente")
    assert data_fingerprint(folder) == expected


@pytest.mark.parametrize("args", [["--split", "hidden"], ["--split", "id", "--folder", "x"], ["--split", "train"]])
def test_ambiguous_arguments_are_rejected(args):
    with pytest.raises(SystemExit):
        main(["--frozen-config", "m.json", *args])
