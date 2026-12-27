"""Test di ensemble (E10a) e CQR (E10b), src/calibrate.py. Architettura §4, Esperimenti §6."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from src.calibrate import Cqr, conformal_rank, ensemble_quantiles, fit_cqr, load_cqr
from src.contracts import INDICES, PREDICTION_COLUMNS, ContractError, check_predictions
from src.metrics_wrapper import official_metrics

SPLIT_HASH = "abc123"
CELLS = [(q, name) for q in range(3) for name in INDICES]


def make_table(run_id="s42", n=20, seed=0, half_width=0.05, shift=0.0, tile="30TXS"):
    """n finestre complete. y e last dipendono solo da `seed`, i quantili anche da shift/half_width."""
    rng = np.random.default_rng(seed)
    last = rng.uniform(0.3, 0.6, size=(n, 3))
    y = last[:, None, :] + rng.normal(0.0, 0.1, size=(n, 3, 3))
    q50 = np.broadcast_to(last[:, None, :] + shift, (n, 3, 3)).reshape(-1)
    return pd.DataFrame({
        "run_id": run_id,
        "sample_id": np.repeat([f"train/{tile}/{i}" for i in range(n)], 9),
        "query": np.tile(np.repeat(np.arange(3), 3), n),
        "index": np.tile(INDICES, 3 * n),
        "target_date": np.tile(np.repeat(["2019-07-05", "2019-07-15", "2019-07-25"], 3), n),
        "horizon_days": np.tile(np.repeat([5, 15, 25], 3), n),
        "q10": q50 - half_width, "q50": q50, "q90": q50 + half_width,
        "y_raw": y.reshape(-1),
        "y_valid": True,
        "last_raw": np.repeat(last, 3, axis=0).reshape(-1),
    })[list(PREDICTION_COLUMNS)]


def ids(table):
    return list(table["sample_id"].unique())


def fit(table, calibration_ids=None):
    return fit_cqr(table, ids(table) if calibration_ids is None else calibration_ids, split_hash=SPLIT_HASH)


def cell(table, query, index):
    return table[(table["query"] == query) & (table["index"] == index)]


def coverage(table):
    return ((table["q10"] <= table["y_raw"]) & (table["y_raw"] <= table["q90"])).mean()


class TestEnsemble:
    def test_mean_of_each_quantile(self):
        members = [make_table("a", shift=0.00, half_width=0.02), make_table("b", shift=0.03, half_width=0.08)]
        out = ensemble_quantiles(members, run_id="e10a")
        for c in ("q10", "q50", "q90"):
            np.testing.assert_allclose(out[c], (members[0][c] + members[1][c]) / 2, rtol=1e-12)
        check_predictions(out)
        assert set(out["run_id"]) == {"e10a"}
        for c in ("sample_id", "query", "index", "target_date", "horizon_days", "y_raw", "y_valid", "last_raw"):
            assert out[c].tolist() == members[0][c].tolist()

    def test_rows_are_aligned_by_key_not_by_position(self):
        a, b = make_table("a"), make_table("b", shift=0.1)
        shuffled = b.sample(frac=1.0, random_state=0)
        pd.testing.assert_frame_equal(ensemble_quantiles([a, shuffled], "e"), ensemble_quantiles([a, b], "e"))

    def test_five_members_stay_ordered(self):
        rng = np.random.default_rng(1)
        members = []
        for i in range(5):
            t = make_table(f"s{i}", n=200)
            t[["q10", "q50", "q90"]] = np.sort(rng.normal(size=(len(t), 3)), axis=1)
            members.append(t)
        check_predictions(ensemble_quantiles(members, "e"))

    def test_missing_targets_are_kept(self):
        members = [make_table("a"), make_table("b", shift=0.1)]
        for t in members:
            t.loc[4, "y_raw"], t.loc[4, "y_valid"] = np.nan, False
        out = ensemble_quantiles(members, "e")
        assert not out.loc[4, "y_valid"] and math.isnan(out.loc[4, "y_raw"])

    def test_members_with_different_windows_fail(self):
        with pytest.raises(ContractError, match="finestre"):
            ensemble_quantiles([make_table("a", n=20), make_table("b", n=19)], "e")

    @pytest.mark.parametrize("column,value", [("y_raw", 0.123), ("target_date", "2019-07-06"), ("last_raw", 0.9)])
    def test_members_with_different_data_fail(self, column, value):
        a, b = make_table("a"), make_table("b", shift=0.1)
        b.loc[0, column] = value
        with pytest.raises(ContractError, match=column):
            ensemble_quantiles([a, b], "e")

    def test_same_run_twice_fails(self):
        with pytest.raises(ContractError, match="run_id"):
            ensemble_quantiles([make_table("a"), make_table("a", shift=0.1)], "e")

    def test_identical_members_fail(self):
        # stesso checkpoint caricato due volte, o modello deterministico: l'ensemble non si applica
        with pytest.raises(ContractError, match="identic"):
            ensemble_quantiles([make_table("a"), make_table("b")], "e")

    def test_one_repeated_checkpoint_among_many_fails(self):
        # Con 5 seed, due copie dello stesso checkpoint pesano doppio.
        shifts = {"a": 0.0, "b": 0.01, "c": 0.02, "d": 0.01}
        tables = [make_table(run_id, shift=shift) for run_id, shift in shifts.items()]
        with pytest.raises(ContractError, match="identic.*b.*d"):
            ensemble_quantiles(tables, "e")

    def test_one_member_is_not_an_ensemble(self):
        with pytest.raises(ValueError, match="2"):
            ensemble_quantiles([make_table("a")], "e")


class TestConformalRank:
    @pytest.mark.parametrize("n,k", [(9, 8), (4, 4), (10, 9), (99, 80), (5426, 4342)])
    def test_known_values(self, n, k):
        assert conformal_rank(n) == k

    @pytest.mark.parametrize("n", [0, 1, 2, 3])
    def test_unavailable_with_too_few_scores(self, n):
        assert conformal_rank(n) is None

    def test_never_off_by_one_for_rounding(self):
        # k è il più piccolo intero con k/(n+1) >= 4/5, verificato con soli interi
        for n in range(4, 20_000):
            k = conformal_rank(n)
            assert 5 * k >= 4 * (n + 1) > 5 * (k - 1)


class TestFit:
    def test_eighth_score_out_of_nine(self):
        table = make_table(n=9)
        cqr = fit(table)
        for q, name in CELLS:
            c = cell(table, q, name)
            scores = sorted(max(lo - y, y - hi) for lo, y, hi in zip(c["q10"], c["y_raw"], c["q90"], strict=True))
            got = cqr.cell(q, name)
            assert (got.n, got.k) == (9, 8)
            assert got.s == pytest.approx(scores[7], abs=1e-15)

    def test_nine_independent_coefficients(self):
        table = make_table()
        changed = table.copy()
        sel = (table["query"] == 1) & (table["index"] == "EVI")
        changed.loc[sel, "y_raw"] += 1.0
        a, b = fit(table), fit(changed)
        assert [c for c in CELLS if a.cell(*c) != b.cell(*c)] == [(1, "EVI")]

    def test_invalid_targets_do_not_count(self):
        table = make_table(n=20)
        row = cell(table, 0, "NDVI").index[0]
        table.loc[row, "y_valid"], table.loc[row, "y_raw"] = False, 1e6
        got = fit(table).cell(0, "NDVI")
        assert got.n == 19 and got.s < 1.0

    def test_too_few_windows_are_declared_unavailable(self):
        got = fit(make_table(n=3)).cell(2, "GNDVI")
        assert (got.n, got.k, got.s) == (3, None, None)

    def test_windows_outside_the_calibration_set_are_refused(self):
        table = make_table(n=20)
        with pytest.raises(ContractError, match="calibrazione"):
            fit(table, ids(table)[:-1])

    def test_incomplete_calibration_set_is_refused(self):
        table = make_table(n=20)
        with pytest.raises(ContractError, match="calibrazione"):
            fit(table, [*ids(table), "train/33SXD/0"])

    def test_official_splits_are_refused(self):
        table = make_table(n=20)
        table["sample_id"] = table["sample_id"].str.replace("train/", "ood-s/")
        with pytest.raises(ContractError, match="ood-s"):
            fit(table)

    def test_mixed_runs_are_refused(self):
        table = pd.concat([make_table("a"), make_table("b")])
        with pytest.raises(ContractError, match="run_id"):
            fit(table)


class TestApply:
    def test_interval_moves_by_s_and_median_stays(self):
        table = make_table(half_width=0.02)
        cqr = fit(table)
        out, projected = cqr.apply(table, run_id="e10b")
        assert projected == 0.0
        s = np.array([cqr.cell(q, i).s for q, i in zip(table["query"], table["index"], strict=True)])
        assert (s > 0).all()
        np.testing.assert_allclose(out["q10"], table["q10"] - s, rtol=1e-12)
        np.testing.assert_allclose(out["q90"], table["q90"] + s, rtol=1e-12)
        assert out["q50"].tolist() == table["q50"].tolist()
        assert set(out["run_id"]) == {"e10b"}
        check_predictions(out)

    def test_too_wide_intervals_shrink(self):
        table = make_table(half_width=0.5)
        out, _ = fit(table).apply(table, "e10b")
        assert ((out["q90"] - out["q10"]) < (table["q90"] - table["q10"])).all()

    def test_crossing_is_projected_on_the_median_and_logged(self):
        calibration = make_table(n=50, half_width=0.5)  # s molto negativo
        cqr = fit(calibration)
        narrow = make_table(n=50, half_width=0.5)
        rows = narrow.index[:45]  # 45 righe su 450 con intervallo quasi nullo
        narrow.loc[rows, "q10"] = narrow.loc[rows, "q50"] - 0.001
        narrow.loc[rows, "q90"] = narrow.loc[rows, "q50"] + 0.001
        out, projected = cqr.apply(narrow, "e10b")
        check_predictions(out)
        assert projected == pytest.approx(0.1)
        assert out.loc[rows, "q10"].tolist() == narrow.loc[rows, "q50"].tolist()

    def test_input_is_not_modified(self):
        table = make_table()
        before = table.copy()
        fit(table).apply(table, "e10b")
        pd.testing.assert_frame_equal(table, before)

    def test_coverage_on_new_exchangeable_windows(self):
        cqr = fit(make_table(n=2000, seed=1, half_width=0.03))
        new = make_table(n=2000, seed=2, half_width=0.03)
        assert coverage(new) < 0.3
        assert coverage(cqr.apply(new, "e10b")[0]) == pytest.approx(0.8, abs=0.02)

    def test_predictions_of_another_model_are_refused(self):
        with pytest.raises(ContractError, match="s43"):
            fit(make_table("s42")).apply(make_table("s43"), "e10b")

    def test_unavailable_correction_is_never_silent(self):
        table = make_table(n=3)
        with pytest.raises(ContractError, match="non disponibile"):
            fit(table).apply(table, "e10b")

    def test_generic_trajectories_are_refused(self):
        # i coefficienti valgono per i tre passi ufficiali, non per giorni arbitrari
        table = make_table()
        extra = cell(table, 2, "NDVI").assign(query=3)
        with pytest.raises(ContractError, match="query"):
            fit(table).apply(pd.concat([table, extra], ignore_index=True), "e10b")


class TestFile:
    def test_save_and_load(self, tmp_path):
        cqr = fit(make_table())
        cqr.save(tmp_path / "runs" / "cqr.json")
        assert load_cqr(tmp_path / "runs" / "cqr.json", split_hash=SPLIT_HASH) == cqr
        assert isinstance(cqr, Cqr)

    def test_file_content(self, tmp_path):
        fit(make_table(n=3)).save(tmp_path / "cqr.json")
        data = json.loads((tmp_path / "cqr.json").read_text(encoding="utf-8"))
        assert data["model_run_id"] == "s42"
        assert data["n_windows"] == 3
        assert len(data["cells"]) == 9
        assert data["cells"][0] == {"query": 0, "index": "NDVI", "n": 3, "k": None, "s": None}

    def test_other_split_is_refused(self, tmp_path):
        fit(make_table()).save(tmp_path / "cqr.json")
        with pytest.raises(ContractError, match="split"):
            load_cqr(tmp_path / "cqr.json", split_hash="altro")


def test_official_metrics_before_and_after():
    calibration = [make_table(f"s{i}", n=500, seed=1, half_width=0.03, shift=0.01 * i) for i in range(5)]
    evaluation = [make_table(f"s{i}", n=500, seed=2, half_width=0.03, shift=0.01 * i, tile="30UYV") for i in range(5)]
    cqr = fit(ensemble_quantiles(calibration, "e10a"))
    e10a = ensemble_quantiles(evaluation, "e10a")
    e10b, _ = cqr.apply(e10a, "e10b")
    naive = e10a[e10a["query"] == 0].pivot(index="sample_id", columns="index", values="last_raw")[list(INDICES)]
    before, after = official_metrics(e10a, naive), official_metrics(e10b, naive)
    for name in INDICES:
        assert after[name]["pinball_loss"] < before[name]["pinball_loss"]
        assert after[name]["mase"] == before[name]["mase"]  # la mediana non cambia
