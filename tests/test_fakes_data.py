"""Test dei fake (F-DATA.4, F-EVAL.2), dello snapshot e della riproducibilità."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.calibrate import ensemble_quantiles, fit_cqr
from src.contracts import TargetScaler, check_predictions
from src.data.snapshot import snapshot_ids
from src.data.split import load_splits, subset_ids, tile_of
from src.fakes.fake_predictions import SEEDS, TILES, write_fake_predictions
from src.fakes.scaler import IdentityScaler
from src.reproducibility import set_seed, software_versions

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "fake_predictions"


def read(subset, seed):
    return pd.read_csv(FIXTURE / f"seed{seed}" / f"{subset}.csv", dtype={"sample_id": str})


def test_identity_scaler_follows_the_contract():
    scaler, x = IdentityScaler(), torch.rand(2, 3, 3)
    assert isinstance(scaler, TargetScaler)
    assert torch.equal(scaler.inverse_targets(scaler.transform_targets(x)), x)


class TestFakePredictions:
    def test_fixture_equals_a_fresh_generation(self, tmp_path):
        write_fake_predictions(tmp_path)
        for seed in SEEDS:
            for subset in TILES:
                fresh = pd.read_csv(tmp_path / f"seed{seed}" / f"{subset}.csv", dtype={"sample_id": str})
                pd.testing.assert_frame_equal(read(subset, seed), fresh, atol=2e-5)

    @pytest.mark.parametrize("subset", TILES)
    def test_nine_tiles_and_same_windows_for_every_seed(self, subset):
        tables = [read(subset, s) for s in SEEDS]
        for t in tables:
            check_predictions(t)
            assert t["y_raw"].equals(tables[0]["y_raw"])
        assert sorted({tile_of(s) for s in tables[0]["sample_id"]}) == sorted(TILES[subset])

    def test_ensemble_and_cqr_do_what_the_docstring_says(self):
        tables = [read("calibration", s) for s in SEEDS]
        ensemble = ensemble_quantiles(tables, "e10a_fake")

        def error(t):
            return (t["q50"] - t["y_raw"]).abs().mean()

        def coverage(t):
            return t["y_raw"].between(t["q10"], t["q90"]).mean()

        assert error(ensemble) < np.mean([error(t) for t in tables])
        assert coverage(ensemble) < 0.6
        cqr = fit_cqr(ensemble, set(ensemble["sample_id"]), split_hash="x")
        assert all(c.s > 0 for c in cqr.cells)
        assert coverage(cqr.apply(ensemble, "e10b_fake")[0]) >= 0.8


def test_snapshot_uses_only_fit_windows():
    splits = load_splits(ROOT / "splits" / "splits.json")
    ids = snapshot_ids(splits)
    assert len(ids) == len(set(ids)) and 900 <= len(ids) <= 1001
    assert set(ids) <= set(subset_ids(splits, "fit"))
    assert {tile_of(s) for s in ids} == set(splits["tiles"]["fit"])
    assert ids == snapshot_ids(splits)


def test_seed_fixes_every_generator():
    def draw():
        g = set_seed(7)
        return np.random.rand(), torch.rand(1).item(), torch.randperm(50, generator=g).tolist()

    assert draw() == draw()
    assert software_versions()["torch"]
