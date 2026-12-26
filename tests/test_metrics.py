"""Test del wrapper delle metriche ufficiali (src/metrics_wrapper.py) e dello script dei docenti (src/metrics.py).

Fixture numeriche: Esperimenti §3.1. I valori attesi sono calcolati a mano, non con il codice
sotto test.
"""
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.contracts import ContractError
from src.metrics_wrapper import naive_from_arrays, official_metrics, selection_metric, table_to_arrays

ROOT = Path(__file__).resolve().parent.parent
# SHA-256 di metrics.py ricevuto dai docenti (email del 06/12/2026). Non va mai cambiato.
OFFICIAL_METRICS_SHA256 = "c22102d45fff2e384181b17fc8e943b216e120d2193acd3b41f52dee5bc8f9ad"

INDICES = ["NDVI", "GNDVI", "EVI"]


def test_official_script_is_unmodified():
    digest = hashlib.sha256((ROOT / "src" / "metrics.py").read_bytes()).hexdigest()
    assert digest == OFFICIAL_METRICS_SHA256


def make_table(n_samples=2, run_id="run_42", **overrides):
    """Tabella completa: n_samples finestre x 3 query x 3 indici.

    q50 = 100*s + 10*q + k identifica la cella; q10 = q50 - 1, q90 = q50 + 1;
    y_raw = q50 + 0.5, last_raw = 100*s + k (uguale per le 3 query).
    """
    rows = []
    for s in range(n_samples):
        for q in range(3):
            for k, name in enumerate(INDICES):
                c = 100.0 * s + 10 * q + k
                rows.append({
                    "run_id": run_id, "sample_id": f"id/45.25/{s}", "query": q, "index": name,
                    "target_date": f"2020-07-{q + 1:02d}", "horizon_days": 5 * (q + 1),
                    "q10": c - 1, "q50": c, "q90": c + 1,
                    "y_raw": c + 0.5, "y_valid": True, "last_raw": 100.0 * s + k,
                })
    t = pd.DataFrame(rows)
    for col, value in overrides.items():
        t[col] = value
    return t


class TestTableToArrays:
    def test_shapes_and_sample_order(self):
        ids, pred, target = table_to_arrays(make_table(n_samples=2))
        assert ids == ["id/45.25/0", "id/45.25/1"]
        assert pred.shape == (2, 3, 3, 3)
        assert target.shape == (2, 3, 3)

    def test_cells_land_on_the_right_axes(self):
        # finestra 1, query 2, indice EVI (k=2): q50 = 100 + 20 + 2 = 122
        _, pred, target = table_to_arrays(make_table(n_samples=2))
        assert pred[1, 2, 2].tolist() == [121.0, 122.0, 123.0]
        assert target[1, 2, 2] == 122.5
        # finestra 0, query 1, GNDVI (k=1): 11
        assert pred[0, 1, 1].tolist() == [10.0, 11.0, 12.0]

    def test_row_order_does_not_matter(self):
        t = make_table(n_samples=2)
        shuffled = t.sample(frac=1.0, random_state=0)
        ids, pred, target = table_to_arrays(shuffled)
        _, pred_ref, target_ref = table_to_arrays(t)
        order = [ids.index(s) for s in ["id/45.25/0", "id/45.25/1"]]
        assert np.array_equal(pred[order], pred_ref)
        assert np.array_equal(target[order], target_ref)

    def test_invalid_target_becomes_nan(self):
        t = make_table(n_samples=1)
        sel = (t["query"] == 1) & (t["index"] == "GNDVI")
        t.loc[sel, "y_valid"] = False
        _, _, target = table_to_arrays(t)
        assert math.isnan(target[0, 1, 1])
        assert np.isfinite(np.delete(target.reshape(-1), 1 * 3 + 1)).all()

    def test_missing_cell_rejected(self):
        t = make_table(n_samples=2)
        t = t[~((t["sample_id"] == "id/45.25/1") & (t["query"] == 2) & (t["index"] == "EVI"))]
        with pytest.raises(ContractError, match="id/45.25/1"):
            table_to_arrays(t)

    def test_several_runs_rejected(self):
        t = pd.concat([make_table(run_id="a"), make_table(run_id="b")])
        with pytest.raises(ContractError, match="run_id"):
            table_to_arrays(t)

    def test_table_is_validated_against_the_contract(self):
        t = make_table(n_samples=1)
        t.loc[0, "q10"] = 99.0  # q10 > q50: tabella fuori contratto
        with pytest.raises(ContractError, match="ordinat"):
            table_to_arrays(t)


# Storia grezza come nei .npz: righe giornaliere, colonne = feature_names.
FEATURES = ["wind", "target_history_avg_NDVI_clear_sky", "target_history_avg_GNDVI_clear_sky",
            "target_history_avg_EVI_clear_sky"]


class TestNaiveFromArrays:
    def test_last_valid_value_per_index(self):
        nan = float("nan")
        # finestra 0: l'ultima riga ha NDVI mascherato -> per NDVI vale la riga precedente
        h0 = np.array([[1.0, 0.30, 0.20, 0.10],
                       [2.0, 0.35, 0.25, 0.15],
                       [3.0, 0.99, 0.27, 0.17]])
        m0 = np.zeros_like(h0, dtype=bool)
        m0[2, 1] = True
        # finestra 1: l'ultima riga ha EVI = NaN senza maschera -> si ignora anche quello
        h1 = np.array([[1.0, 0.50, 0.40, 0.30],
                       [2.0, 0.55, 0.45, nan]])
        m1 = np.zeros_like(h1, dtype=bool)
        naive = naive_from_arrays([h0, h1], [m0, m1], FEATURES, ["s0", "s1"])
        assert list(naive.columns) == INDICES
        assert list(naive.index) == ["s0", "s1"]
        assert naive.loc["s0"].tolist() == pytest.approx([0.35, 0.27, 0.17])
        assert naive.loc["s1"].tolist() == pytest.approx([0.55, 0.45, 0.30])

    def test_sample_ids_must_match_windows(self):
        h = np.zeros((2, 4))
        with pytest.raises(ValueError, match="sample_id"):
            naive_from_arrays([h, h], [h.astype(bool)] * 2, FEATURES, ["only_one"])


# ---------------------------------------------------------------------------
# Fixture di Esperimenti §3.1: una finestra, stessa cella su 3 query x 3 indici.
# ---------------------------------------------------------------------------
def fixture_table(y=0.6, last=0.5, q=(0.4, 0.55, 0.7), n_samples=1):
    rows = []
    for s in range(n_samples):
        for qi in range(3):
            for name in INDICES:
                rows.append({
                    "run_id": "fix", "sample_id": f"id/29SND/{s}", "query": qi, "index": name,
                    "target_date": f"2020-06-{qi + 10}", "horizon_days": qi + 1,
                    "q10": q[0], "q50": q[1], "q90": q[2],
                    "y_raw": y, "y_valid": True, "last_raw": last,
                })
    return pd.DataFrame(rows)


def naive_for(table, value=None):
    """Persistenza costante per finestra (default: il last_raw della tabella)."""
    ids = list(pd.unique(table["sample_id"]))
    v = table.groupby("sample_id")["last_raw"].first() if value is None else pd.Series(value, index=ids)
    return pd.DataFrame({name: v.loc[ids].to_numpy() for name in INDICES}, index=pd.Index(ids, name="sample_id"))


def cell(t, query, index):
    return (t["query"] == query) & (t["index"] == index)


class TestOfficialMetrics:
    def test_simple_fixture(self):
        # y=0.6, last=0.5, q=[0.4, 0.55, 0.7]; numeri calcolati a mano in Esperimenti §3.1
        t = fixture_table()
        res = official_metrics(t, naive_for(t))
        assert set(res) == set(INDICES)
        for name in INDICES:
            m = res[name]
            assert m["n_items"] == 3 and m["n_windows"] == 1
            assert m["mae"] == pytest.approx(0.05)
            assert m["rmse"] == pytest.approx(0.05)
            assert m["wmape"] == pytest.approx(0.05 / 0.6)
            assert m["mase"] == pytest.approx(0.5)
            assert m["coverage"] == pytest.approx(1.0)
            assert m["interval_width"] == pytest.approx(0.3)
            assert m["pinball_q0.10"] == pytest.approx(0.02)
            assert m["pinball_q0.50"] == pytest.approx(0.025)
            assert m["pinball_q0.90"] == pytest.approx(0.01)
            assert m["pinball_loss"] == pytest.approx(0.055 / 3)
            assert m["crps"] == pytest.approx(0.032)
            assert m["crossing_rate"] == 0.0

    def test_persistence_has_mase_one(self):
        # E0a: q50 = last; target diversi per passo, così il denominatore non è zero
        t = fixture_table(last=0.5, q=(0.45, 0.5, 0.55))
        for qi, y in enumerate([0.6, 0.7, 0.4]):
            t.loc[t["query"] == qi, "y_raw"] = y
        res = official_metrics(t, naive_for(t))
        for name in INDICES:
            assert res[name]["mase"] == pytest.approx(1.0)

    def test_target_above_threshold_excluded(self):
        t = fixture_table()
        t.loc[cell(t, 2, "EVI"), "y_raw"] = 1.2  # |y| > 1: escluso dallo script ufficiale
        res = official_metrics(t, naive_for(t))
        assert res["EVI"]["n_items"] == 2
        assert res["NDVI"]["n_items"] == 3
        assert res["EVI"]["mae"] == pytest.approx(0.05)  # restano solo item con errore 0.05

    def test_invalid_target_excluded(self):
        t = fixture_table()
        t.loc[cell(t, 0, "GNDVI"), "y_valid"] = False
        t.loc[cell(t, 0, "GNDVI"), "y_raw"] = float("nan")
        res = official_metrics(t, naive_for(t))
        assert res["GNDVI"]["n_items"] == 2
        assert res["NDVI"]["n_items"] == 3

    def test_target_on_interval_bound_is_covered(self):
        t = fixture_table(y=0.7, q=(0.4, 0.55, 0.7))  # y == q90
        assert official_metrics(t, naive_for(t))["NDVI"]["coverage"] == 1.0

    def test_zero_persistence_error_gives_nan_mase(self):
        t = fixture_table(y=0.5, last=0.5)
        m = official_metrics(t, naive_for(t))["NDVI"]
        assert math.isnan(m["mase"])
        assert m["mae"] == pytest.approx(0.05)

    def test_threshold_none_keeps_large_targets(self):
        t = fixture_table()
        t.loc[cell(t, 2, "EVI"), "y_raw"] = 1.2
        assert official_metrics(t, naive_for(t), threshold=None)["EVI"]["n_items"] == 3

    def test_last_raw_must_match_official_persistence(self):
        # last_raw della tabella diverso dalla persistenza sui dati grezzi: es. calcolata
        # su dati normalizzati o riempiti
        t = fixture_table(last=0.5)
        with pytest.raises(ContractError, match="last_raw"):
            official_metrics(t, naive_for(t, value=0.48))

    def test_missing_naive_for_a_window_rejected(self):
        t = fixture_table(n_samples=2)
        naive = naive_for(t).iloc[:1]
        with pytest.raises(ContractError, match="id/29SND/1"):
            official_metrics(t, naive)


class TestSelectionMetric:
    def test_mean_of_pinball_over_indices(self):
        res = {"NDVI": {"pinball_loss": 0.1}, "GNDVI": {"pinball_loss": 0.2}, "EVI": {"pinball_loss": 0.6}}
        assert selection_metric(res) == pytest.approx(0.3)

    def test_requires_all_three_indices(self):
        with pytest.raises(KeyError):
            selection_metric({"NDVI": {"pinball_loss": 0.1}, "GNDVI": {"pinball_loss": 0.2}})

    def test_on_fixture(self):
        t = fixture_table()
        assert selection_metric(official_metrics(t, naive_for(t))) == pytest.approx(0.055 / 3)
