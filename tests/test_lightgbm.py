"""Test di E0b, LightGBM a quantili (src/baselines.py), owner C.

Definizione (Esperimenti §4, E0b): 9 regressori, uno per indice e quantile, condivisi fra i passi;
target grezzi; early stopping sulla validazione; quantili riordinati se si incrociano.

Le feature qui sono finte, con un segnale noto: y = last + 0.1 * signal + rumore. Quelle vere sono i
136 aggregati causali di A.
"""
import json

import numpy as np
import pandas as pd
import pytest

from src.baselines import LightGBMBaseline, PersistenceBaseline, sort_quantiles
from src.contracts import INDICES, ContractError, check_predictions
from src.evaluate import TARGET_COLUMNS
from src.files import hash_ids
from tests.test_baselines import make_targets

NOISE = 0.02
SMALL = {"n_estimators": 60, "learning_rate": 0.2, "num_leaves": 7, "min_child_samples": 20}


def draw(n, seed, area):
    """(feature, target) di n finestre di train; `area` distingue gli insiemi."""
    rng = np.random.default_rng(seed)
    last = rng.uniform(0.2, 0.8, size=(n, 3))
    signal = rng.normal(size=(n, 3))
    y = last[:, None, :] + 0.1 * signal[:, :, None] + rng.normal(0.0, NOISE, size=(n, 3, 3))
    targets = make_targets(last, y, split="train")
    targets["sample_id"] = targets["sample_id"].str.replace("90ZZA", area)
    index = pd.MultiIndex.from_tuples(
        [(f"train/{area}/{i}", q) for i in range(n) for q in range(3)], names=["sample_id", "query"]
    )
    features = pd.DataFrame(np.repeat(last, 3, axis=0), index=index, columns=[f"last_{k}" for k in INDICES])
    return features.assign(signal=signal.ravel(), junk=rng.normal(size=3 * n)), targets


FIT, VAL = draw(500, 0, "90AAA"), draw(200, 1, "90BBB")
FIT_HASH = hash_ids(f"train/90AAA/{i}" for i in range(500))


def fitted(fit=FIT, val=VAL, seed=42, **params):
    return LightGBMBaseline(seed=seed, **{**SMALL, **params}).fit(*fit, *val, split_hash="abc")


@pytest.fixture(scope="module")
def model():
    return fitted()


@pytest.fixture(scope="module")
def new():
    return draw(400, 2, "90CCC")


def pinball(table):
    y = table["y_raw"].to_numpy()
    losses = [np.maximum(t * (y - table[c]), (t - 1) * (y - table[c])) for c, t in
              (("q10", 0.1), ("q50", 0.5), ("q90", 0.9))]
    return float(np.mean(losses))


# --- previsione ---------------------------------------------------------------------------------

def test_learns_the_known_signal(model, new):
    table, _ = model.predict(*new, run_id="e0b")
    persistence = PersistenceBaseline().fit(FIT[1]).predict(new[1], run_id="e0a")
    assert pinball(table) < 0.5 * pinball(persistence)
    covered = (table["y_raw"] >= table["q10"]) & (table["y_raw"] <= table["q90"])
    assert covered.mean() == pytest.approx(0.80, abs=0.12)


def test_prediction_table_respects_contract(model, new):
    table, crossing = model.predict(*new, run_id="e0b_seed42")
    check_predictions(table)
    assert set(table["run_id"]) == {"e0b_seed42"}
    pd.testing.assert_frame_equal(table[list(TARGET_COLUMNS)], new[1])
    assert set(crossing) == set(INDICES)


def test_features_are_aligned_by_key_not_by_position(model, new):
    features, targets = new
    expected, _ = model.predict(features, targets, run_id="e0b")
    got, _ = model.predict(features.sample(frac=1.0, random_state=0), targets, run_id="e0b")
    pd.testing.assert_frame_equal(got, expected)


def test_steps_share_the_same_regressors(model, new):
    # Il numero del passo non è una feature: con feature uguali la previsione è uguale.
    features, targets = new[0].copy(), new[1]
    features.loc[:, :] = features.iloc[0].to_numpy()
    table, _ = model.predict(features, targets, run_id="e0b")
    assert (table.groupby("index")["q50"].nunique() == 1).all()


def test_labels_are_not_needed_to_predict(model, new):
    features, targets = new
    blind = targets.assign(y_raw=np.nan, y_valid=False)
    expected, _ = model.predict(features, targets, run_id="e0b")
    got, _ = model.predict(features, blind, run_id="e0b")
    np.testing.assert_array_equal(got[["q10", "q50", "q90"]], expected[["q10", "q50", "q90"]])


def test_sort_quantiles_counts_crossings_before_sorting():
    raw = np.array([[0.1, 0.2, 0.3], [0.2, 0.1, 0.3], [0.1, 0.4, 0.3], [0.2, 0.2, 0.2]])
    ordered, crossed = sort_quantiles(raw)
    np.testing.assert_array_equal(ordered, [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3], [0.1, 0.3, 0.4], [0.2, 0.2, 0.2]])
    assert crossed.tolist() == [False, True, True, False]


# --- fit ----------------------------------------------------------------------------------------

def test_invalid_targets_are_ignored_in_fit_and_early_stopping(new):
    def spoil(data):
        features, targets = data
        bad = targets["sample_id"].isin(targets["sample_id"].unique()[:50])
        kept = targets[~bad]
        return (features, targets.assign(y_raw=targets["y_raw"].mask(bad, 5.0), y_valid=~bad)), (features, kept)

    (fit_junk, fit_kept), (val_junk, val_kept) = spoil(FIT), spoil(VAL)
    got, _ = fitted(fit_junk, val_junk).predict(*new, run_id="e0b")
    expected, _ = fitted(fit_kept, val_kept).predict(*new, run_id="e0b")
    pd.testing.assert_frame_equal(got, expected)


def test_early_stopping_uses_the_validation_set():
    # Validazione con il segnale invertito: ogni albero in più la peggiora, ci si ferma subito.
    features, targets = VAL
    against = (features.assign(signal=-features["signal"]), targets)
    stopped = fitted(val=against).state()["n_trees"]
    normal = fitted().state()["n_trees"]
    for name in INDICES:
        assert stopped[name]["q50"] < normal[name]["q50"]


def test_state_records_what_is_needed_to_repeat_the_run(model):
    state = model.state()
    assert state["model"] == "e0b_lightgbm"
    assert (state["seed"], state["split_hash"], state["target_scale"]) == (42, "abc", "raw")
    assert state["params"]["num_leaves"] == 7
    assert state["features"] == list(FIT[0].columns)
    assert set(state["n_trees"]) == set(INDICES)
    for per_quantile in state["n_trees"].values():
        assert set(per_quantile) == {"q10", "q50", "q90"}
        assert all(1 <= n <= 60 for n in per_quantile.values())
    json.dumps(state, allow_nan=False)


def test_defaults_are_those_of_the_protocol():
    params = LightGBMBaseline().params
    expected = {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50,
                "subsample": 1.0, "colsample_bytree": 1.0}
    assert {k: params[k] for k in expected} == expected


def test_unknown_parameter_is_rejected():
    with pytest.raises(ValueError, match="num_leafs"):
        LightGBMBaseline(num_leafs=7)


def test_seed_does_not_change_the_default_model(model, new):
    # Senza campionamento di righe e colonne LightGBM è deterministico: basta una run.
    expected, _ = model.predict(*new, run_id="e0b")
    got, _ = fitted(seed=43).predict(*new, run_id="e0b")
    pd.testing.assert_frame_equal(got, expected)


# --- refit --------------------------------------------------------------------------------------

def test_refit_uses_the_given_number_of_trees(new):
    n_trees = {name: {"q10": 3, "q50": 5, "q90": 4} for name in INDICES}
    model = LightGBMBaseline(**SMALL).refit(*FIT, n_trees, split_hash="abc")
    assert model.state()["n_trees"] == n_trees
    check_predictions(model.predict(*new, run_id="e0b")[0])


def test_refit_on_the_same_data_reproduces_the_early_stopped_model(model, new):
    again = LightGBMBaseline(**SMALL).refit(*FIT, model.state()["n_trees"], split_hash="abc")
    expected, _ = model.predict(*new, run_id="e0b")
    got, _ = again.predict(*new, run_id="e0b")
    pd.testing.assert_frame_equal(got, expected)


# --- controlli ----------------------------------------------------------------------------------

def rename(data, old, new):
    features, targets = data
    features = features.rename(index=lambda s: s.replace(old, new) if isinstance(s, str) else s)
    return features, targets.assign(sample_id=targets["sample_id"].str.replace(old, new))


@pytest.mark.parametrize("which", ["fit", "val"])
def test_only_train_windows_are_accepted_in_fit(which):
    data = {"fit": FIT, "val": VAL}
    data[which] = rename(data[which], "train/", "ood-s/")
    with pytest.raises(ContractError, match="ood-s"):
        fitted(**data)


def test_windows_shared_by_fit_and_validation_are_rejected():
    with pytest.raises(ContractError, match="validazione"):
        fitted(val=FIT)


def test_missing_feature_rows_are_rejected(model, new):
    features, targets = new
    with pytest.raises(ContractError, match="train/90CCC/0"):
        model.predict(features.iloc[1:], targets, run_id="e0b")


def test_duplicated_feature_rows_are_rejected(model, new):
    features, targets = new
    with pytest.raises(ContractError, match="duplicat"):
        model.predict(pd.concat([features, features.iloc[:1]]), targets, run_id="e0b")


def test_non_finite_features_are_rejected(model, new):
    features, targets = new[0].copy(), new[1]
    features.iloc[0, features.columns.get_loc("signal")] = np.nan
    with pytest.raises(ContractError, match="signal"):
        model.predict(features, targets, run_id="e0b")


def test_different_or_reordered_columns_are_rejected(model, new):
    features, targets = new
    with pytest.raises(ContractError, match="colonne"):
        model.predict(features[features.columns[::-1]], targets, run_id="e0b")


def test_index_without_valid_targets_is_rejected():
    features, targets = FIT
    with pytest.raises(ValueError, match="GNDVI"):
        fitted(fit=(features, targets.assign(y_valid=targets["index"] != "GNDVI")))


def test_use_before_fit_is_rejected(new, tmp_path):
    empty = LightGBMBaseline()
    for call in (lambda: empty.predict(*new, run_id="e0b"), empty.state, lambda: empty.save(tmp_path / "m.json")):
        with pytest.raises(RuntimeError, match="fit"):
            call()


# --- file salvato -------------------------------------------------------------------------------

def test_saved_model_gives_the_same_predictions(model, new, tmp_path):
    loaded = LightGBMBaseline.load(model.save(tmp_path / "e0b.json"), split_hash="abc", fit_ids_hash=FIT_HASH)
    assert loaded.state() == model.state()
    expected, _ = model.predict(*new, run_id="e0b")
    got, _ = loaded.predict(*new, run_id="e0b")
    pd.testing.assert_frame_equal(got, expected)


def test_model_of_another_split_is_rejected(model, tmp_path):
    path = model.save(tmp_path / "e0b.json")
    with pytest.raises(ContractError, match="split"):
        LightGBMBaseline.load(path, split_hash="altro", fit_ids_hash=FIT_HASH)


def test_model_of_other_windows_is_rejected(model, tmp_path):
    # Il modello del tuning non si può usare al posto di quello del refit.
    path = model.save(tmp_path / "e0b.json")
    with pytest.raises(ContractError, match="finestre"):
        LightGBMBaseline.load(path, split_hash="abc", fit_ids_hash=hash_ids([*FIT[1]["sample_id"], "train/90BBB/0"]))


def test_foreign_file_is_rejected(tmp_path):
    path = tmp_path / "scaler.json"
    path.write_text('{"format_version": 1, "split_hash": "abc"}', encoding="utf-8")
    with pytest.raises(ContractError, match="E0b"):
        LightGBMBaseline.load(path, split_hash="abc", fit_ids_hash=FIT_HASH)
