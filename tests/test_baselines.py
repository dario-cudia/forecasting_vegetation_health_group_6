"""Test della persistenza probabilistica E0a (src/baselines.py), owner C.

Definizione (Esperimenti §4, E0a): per ogni passo h e indice k, sui soli fit, residui grezzi
r = y - last; q50 = last; q10 = last + min(Q10(r), 0); q90 = last + max(Q90(r), 0), con i
quantili empirici di default di NumPy (lineari).
"""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.baselines import PersistenceBaseline
from src.contracts import INDICES, ContractError, check_predictions
from src.evaluate import TARGET_COLUMNS, evaluate_split, read_area, targets_table
from src.files import hash_ids
from tests.area_files import write_area

FIT_HASH = hash_ids(f"fit/90ZZA/{i}" for i in range(5))  # finestre di residual_case


def make_targets(last, y, valid=None, split="fit"):
    """Tabella TARGET_COLUMNS da last (N, 3) e y (N, 3 passi, 3 indici)."""
    last, y = np.asarray(last, dtype=float), np.asarray(y, dtype=float)
    valid = np.ones(y.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    rows = []
    for i in range(y.shape[0]):
        for q in range(3):
            for k, name in enumerate(INDICES):
                rows.append({
                    "sample_id": f"{split}/90ZZA/{i}", "query": q, "index": name,
                    "target_date": "2021-06-01", "horizon_days": 10 * (q + 1),
                    "y_raw": y[i, q, k], "y_valid": bool(valid[i, q, k]), "last_raw": last[i, k],
                })
    return pd.DataFrame(rows, columns=list(TARGET_COLUMNS))


def cell(table, query, index, sample_id=None):
    sel = (table["query"] == query) & (table["index"] == index)
    if sample_id is not None:
        sel &= table["sample_id"] == sample_id
    return table[sel].iloc[0]


def residual_case():
    """5 finestre con last = 0.5; per (passo 0, NDVI) i residui sono -0.1, 0, 0.1, 0.2, 0.3.

    Quantili lineari a mano: Q10 = -0.1 + 0.4 * 0.1 = -0.06, Q90 = 0.2 + 0.6 * 0.1 = 0.26.
    Le altre celle hanno residuo 0.
    """
    last = np.full((5, 3), 0.5)
    y = np.full((5, 3, 3), 0.5)
    y[:, 0, 0] = 0.5 + np.array([-0.1, 0.0, 0.1, 0.2, 0.3])
    return last, y


def test_offsets_are_linear_quantiles_of_residuals():
    last, y = residual_case()
    model = PersistenceBaseline().fit(make_targets(last, y))
    pred = model.predict(make_targets(np.full((1, 3), 0.4), np.full((1, 3, 3), 0.4), split="val"), run_id="e0a")
    row = cell(pred, 0, "NDVI")
    assert row["q10"] == pytest.approx(0.4 - 0.06)
    assert row["q50"] == pytest.approx(0.4)
    assert row["q90"] == pytest.approx(0.4 + 0.26)


def test_offsets_are_separate_per_step_and_index():
    last, y = residual_case()
    model = PersistenceBaseline().fit(make_targets(last, y))
    pred = model.predict(make_targets(np.full((1, 3), 0.4), np.full((1, 3, 3), 0.4), split="val"), run_id="e0a")
    # Stesso indice, passo diverso; stesso passo, indice diverso: residui tutti zero.
    for query, index in ((1, "NDVI"), (0, "GNDVI")):
        row = cell(pred, query, index)
        assert row["q10"] == pytest.approx(0.4)
        assert row["q90"] == pytest.approx(0.4)


def test_median_is_last_value():
    last, y = residual_case()
    last[2] = (0.1, 0.2, 0.3)
    targets = make_targets(last, y)
    pred = PersistenceBaseline().fit(targets).predict(targets, run_id="e0a")
    np.testing.assert_allclose(pred["q50"], targets["last_raw"])


def test_index_never_observed_uses_fit_target_quantiles():
    # Senza `last` non c'è persistenza: si usano i quantili dei target di fit della stessa cella.
    # (passo 0, NDVI): y = 0.4, 0.5, 0.6, 0.7, 0.8 -> Q10 = 0.44, Q50 = 0.6, Q90 = 0.76.
    model = PersistenceBaseline().fit(make_targets(*residual_case()))
    targets = make_targets([[np.nan, 0.4, 0.4]], np.full((1, 3, 3), 0.4), split="val")
    with pytest.warns(RuntimeWarning, match="1 finestr"):
        pred = model.predict(targets, run_id="e0a")

    missing = cell(pred, 0, "NDVI")
    assert [missing["q10"], missing["q50"], missing["q90"]] == pytest.approx([0.44, 0.6, 0.76])
    assert np.isnan(missing["last_raw"])  # resta visibile nella tabella
    assert cell(pred, 0, "GNDVI")["q50"] == pytest.approx(0.4)  # gli altri indici usano la persistenza


def test_index_never_observed_does_not_stop_the_evaluation(tmp_path):
    model = PersistenceBaseline().fit(make_targets(*residual_case()))
    area = read_area(write_area(tmp_path, "45.25", np.full((2, 3, 3), 0.6), np.full((2, 3), 0.5)))
    mask = area.history_mask.copy()
    mask[0] = mask[0].copy()
    mask[0][:, area.feature_names.index("target_history_avg_EVI_clear_sky")] = True
    area = replace(area, history_mask=mask)
    with pytest.warns(RuntimeWarning, match="1 finestr"):
        pred = model.predict(targets_table(area, "hidden"), run_id="e0a")
    res = evaluate_split(pred, [area], "hidden")
    assert {name: res[name]["n_items"] for name in INDICES} == {"NDVI": 6, "GNDVI": 6, "EVI": 6}


def test_offsets_are_clipped_at_the_median():
    # Residui tutti positivi a (passo 0, NDVI) e tutti negativi a (passo 0, EVI).
    last = np.full((3, 3), 0.5)
    y = np.full((3, 3, 3), 0.5)
    y[:, 0, 0] = 0.5 + np.array([0.1, 0.2, 0.3])
    y[:, 0, 2] = 0.5 - np.array([0.1, 0.2, 0.3])
    model = PersistenceBaseline().fit(make_targets(last, y))
    pred = model.predict(make_targets(np.full((1, 3), 0.4), np.full((1, 3, 3), 0.4), split="val"), run_id="e0a")

    ndvi, evi = cell(pred, 0, "NDVI"), cell(pred, 0, "EVI")
    assert ndvi["q10"] == pytest.approx(0.4)  # Q10 = 0.12 > 0 -> tagliato a 0
    assert ndvi["q90"] == pytest.approx(0.4 + 0.28)  # 0.2 + 0.8 * 0.1
    assert evi["q90"] == pytest.approx(0.4)  # Q90 = -0.12 < 0 -> tagliato a 0
    assert evi["q10"] == pytest.approx(0.4 - 0.28)

    state = model.state()
    assert state["n_clipped_lower"] == 1
    assert state["n_clipped_upper"] == 1


def test_invalid_targets_are_ignored_in_fit():
    last, y = residual_case()
    valid = np.ones(y.shape, dtype=bool)
    y_junk = np.concatenate([y, np.full((1, 3, 3), 5.0)])  # finestra con target spazzatura
    valid = np.concatenate([valid, np.zeros((1, 3, 3), dtype=bool)])
    last_junk = np.concatenate([last, np.full((1, 3), 0.5)])
    model = PersistenceBaseline().fit(make_targets(last_junk, y_junk, valid))
    pred = model.predict(make_targets(np.full((1, 3), 0.4), np.full((1, 3, 3), 0.4), split="val"), run_id="e0a")
    assert cell(pred, 0, "NDVI")["q90"] == pytest.approx(0.4 + 0.26)
    assert model.state()["cells"][0]["n"] == 5


def test_prediction_table_respects_contract():
    last, y = residual_case()
    targets = make_targets(last, y)
    pred = PersistenceBaseline().fit(targets).predict(targets, run_id="e0a_seed0")
    check_predictions(pred)
    assert len(pred) == len(targets)
    assert set(pred["run_id"]) == {"e0a_seed0"}
    pd.testing.assert_frame_equal(pred[list(TARGET_COLUMNS)], targets)


def test_state_records_method_and_counts():
    last, y = residual_case()
    state = PersistenceBaseline().fit(make_targets(last, y)).state()
    assert state["method"] == "linear"
    assert len(state["cells"]) == 9
    first = state["cells"][0]
    assert (first["query"], first["index"], first["n"]) == (0, "NDVI", 5)
    assert first["residual_q10"] == pytest.approx(-0.06)
    assert first["residual_q90"] == pytest.approx(0.26)


def test_predict_before_fit_is_rejected():
    last, y = residual_case()
    with pytest.raises(RuntimeError, match="fit"):
        PersistenceBaseline().predict(make_targets(last, y), run_id="e0a")


def test_cell_without_valid_residuals_is_rejected():
    last, y = residual_case()
    valid = np.ones(y.shape, dtype=bool)
    valid[:, 2, 1] = False  # nessun target valido per (passo 2, GNDVI)
    with pytest.raises(ValueError, match="GNDVI"):
        PersistenceBaseline().fit(make_targets(last, y, valid))


def test_known_noise_gives_nominal_coverage():
    # Segnale noto: y = last + N(0, 0.05) a ogni passo. Offset attesi ±1.2816 * 0.05,
    # copertura dell'intervallo 10-90 vicina all'80% su finestre nuove.
    rng = np.random.default_rng(0)

    def draw(n):
        last = rng.uniform(0.2, 0.8, size=(n, 3))
        return last, last[:, None, :] + rng.normal(0.0, 0.05, size=(n, 3, 3))

    model = PersistenceBaseline().fit(make_targets(*draw(4000)))
    for c in model.state()["cells"]:
        assert c["residual_q10"] == pytest.approx(-1.2816 * 0.05, abs=0.004)
        assert c["residual_q90"] == pytest.approx(1.2816 * 0.05, abs=0.004)

    pred = model.predict(make_targets(*draw(2000), split="val"), run_id="e0a")
    covered = (pred["y_raw"] >= pred["q10"]) & (pred["y_raw"] <= pred["q90"])
    assert covered.mean() == pytest.approx(0.80, abs=0.02)


def test_mase_is_one_on_hidden_format_area(tmp_path):
    # Fit su un'area tile, valutazione su un'area a cella di latitudine con target_mask parziale.
    rng = np.random.default_rng(1)
    fit_last = rng.uniform(0.3, 0.7, size=(6, 3))
    fit_y = fit_last[:, None, :] + rng.normal(0.0, 0.05, size=(6, 3, 3))
    fit_area = read_area(write_area(tmp_path / "fit", "90ZZA", fit_y, fit_last))

    hid_last = rng.uniform(0.3, 0.7, size=(4, 3))
    hid_y = hid_last[:, None, :] + rng.normal(0.0, 0.05, size=(4, 3, 3))
    mask = np.zeros((4, 3, 3), dtype=bool)
    mask[0, 1, :] = True
    mask[3, 2, 1] = True
    hidden = read_area(write_area(tmp_path / "hidden", "45.25", hid_y, hid_last, target_mask=mask))

    model = PersistenceBaseline().fit(targets_table(fit_area, "fit"))
    pred = model.predict(targets_table(hidden, "hidden"), run_id="e0a")
    res = evaluate_split(pred, [hidden], "hidden")
    for name in INDICES:
        assert res[name]["mase"] == pytest.approx(1.0, abs=1e-6)


def test_saved_persistence_gives_the_same_predictions(tmp_path):
    targets = make_targets(*residual_case())
    model = PersistenceBaseline().fit(targets)
    path = model.save(tmp_path / "e0a.json", split_hash="s")
    loaded = PersistenceBaseline.load(path, split_hash="s", fit_ids_hash=FIT_HASH)
    assert loaded.state() == model.state()
    pd.testing.assert_frame_equal(loaded.predict(targets, "e0a"), model.predict(targets, "e0a"))


def test_persistence_of_another_split_is_rejected(tmp_path):
    path = PersistenceBaseline().fit(make_targets(*residual_case())).save(tmp_path / "e0a.json", split_hash="s")
    with pytest.raises(ContractError, match="split"):
        PersistenceBaseline.load(path, split_hash="altro", fit_ids_hash=FIT_HASH)


def test_persistence_of_other_windows_is_rejected(tmp_path):
    # Tuning e refit hanno lo stesso splits.json: li distinguono solo le finestre di fit.
    path = PersistenceBaseline().fit(make_targets(*residual_case())).save(tmp_path / "e0a.json", split_hash="s")
    with pytest.raises(ContractError, match="finestre"):
        PersistenceBaseline.load(path, split_hash="s", fit_ids_hash=hash_ids(["fit/90ZZA/0"]))


def test_foreign_file_is_not_a_persistence(tmp_path):
    path = tmp_path / "altro.json"
    path.write_text('{"format_version": 2, "split_hash": "s"}', encoding="utf-8")
    with pytest.raises(ContractError, match="E0a"):
        PersistenceBaseline.load(path, split_hash="s", fit_ids_hash=FIT_HASH)


def test_model_saved_without_target_quantiles_is_refused(tmp_path):
    # Formato 1: senza target_q10/50/90 fallirebbe solo alla prima finestra con un indice mai osservato.
    path = PersistenceBaseline().fit(make_targets(*residual_case())).save(tmp_path / "model.json", split_hash="s")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["format_version"] = 1
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ContractError, match="model.json"):
        PersistenceBaseline.load(path, split_hash="s", fit_ids_hash=FIT_HASH)
