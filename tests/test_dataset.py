"""Test di dataset, collate e aggregati (src/data/dataset.py, collate.py, features.py)."""
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.contracts import MODEL_INPUT_KEYS, WX_FOURIER, WX_IS_FUTURE, WX_METEO, WX_MISSING, ContractError, check_batch
from src.data.collate import collate
from src.data.dataset import VegetationDataset
from src.data.features import (
    AGGREGATE_NAMES, N_AGGREGATES, STATISTICS, aggregate_at_queries, aggregates_table, features_for, veg_daily_sparse,
)
from src.data.scaling import WEATHER_FEATURES, fit_scaler
from src.data.schema import FOURIER, VEGETATION, WEATHER, read_windows
from src.evaluate import targets_table
from src.fakes.scaler import IdentityScaler
from tests.area_files import write_area
from tests.recurrent_inputs import make_inputs


def make_area(folder, name="29SND", n=4, seed=0):
    """Area finta con futuri di lunghezza diversa e buchi nel meteo."""
    rng = np.random.default_rng(seed)
    area = read_windows(write_area(folder, name, rng.uniform(0.2, 0.8, (n, 3, 3)), rng.uniform(0.2, 0.8, (n, 3))))
    for i in range(n):
        keep = 30 - i  # l'ultimo target resta sull'ultimo giorno di futuro
        for values in (area.future, area.future_mask, area.future_timestamps):
            values[i] = values[i][:keep]
        area.target_positions[i, 2] = keep - 1
        area.target_timestamps[i, 2] = area.future_timestamps[i][-1]
        for values, mask in ((area.history[i], area.history_mask[i]), (area.future[i], area.future_mask[i])):
            holes = rng.random((len(values), 8)) < 0.2
            mask[:, WEATHER] = holes
            values[:, WEATHER][holes] = np.nan
    return area


@pytest.fixture
def area(tmp_path):
    return make_area(tmp_path)


@pytest.fixture
def batch(area):
    dataset = VegetationDataset([area], IdentityScaler())
    return collate([dataset[i] for i in range(len(dataset))])


def inputs(batch):
    return [batch[k] for k in MODEL_INPUT_KEYS]


class TestDataset:
    def test_contract_for_one_and_many_windows(self, area):
        dataset = VegetationDataset([area], fit_scaler([area], [f"train/29SND/{i}" for i in range(4)], split_hash="x"))
        for size in (1, 3, 4):
            for batch in DataLoader(dataset, batch_size=size, collate_fn=collate):
                check_batch(batch)

    def test_known_window(self, area, batch):
        """area_files: osservazioni ai giorni 0, 10 e 20 di 21; target alle posizioni 9, 19 e ultima."""
        last = torch.from_numpy(area.history[1][20, VEGETATION])
        assert torch.allclose(batch["last_raw"][1], last)
        assert torch.allclose(batch["veg"][1, 6:9], last)
        assert torch.allclose(batch["veg"][1, 9:12], torch.tensor([20.0, 10.0, 0.0]) / 30)
        assert torch.allclose(batch["veg"][1, 12:], torch.tensor(0.03), atol=1e-5)  # +0,01 ogni 10 giorni
        assert batch["query_idx"][1].tolist() == [30, 40, 49]
        assert batch["horizon_days"][1].tolist() == [10, 20, 29]
        assert (batch["history_len"][1], batch["future_len"][1]) == (21, 29)

    def test_weather_channels(self, area, batch):
        raw = np.concatenate([area.history[2], area.future[2]])
        mask = np.concatenate([area.history_mask[2], area.future_mask[2]])[:, WEATHER]
        wx = batch["wx"][2, : len(raw)].numpy()
        np.testing.assert_allclose(wx[:, WX_METEO], np.where(mask, 0, raw[:, WEATHER]), rtol=1e-6)
        np.testing.assert_array_equal(wx[:, WX_MISSING], mask)
        np.testing.assert_allclose(wx[:, WX_FOURIER], raw[:, FOURIER])
        np.testing.assert_array_equal(wx[:, WX_IS_FUTURE], np.arange(len(raw)) >= 21)

    def test_padding_only_at_the_end(self, batch):
        pad = batch["wx"][3, 48:]
        assert len(pad) == 3 and not batch["wx_valid"][3, 48:].any()
        assert (pad[:, WX_MISSING] == 1).all()
        assert (pad[:, WX_METEO] == 0).all() and (pad[:, WX_FOURIER] == 0).all() and (pad[:, WX_IS_FUTURE] == 0).all()

    def test_zero_fill_comes_after_scaling(self, area):
        scaler = fit_scaler([area], ["train/29SND/0"], split_hash="x")
        sample = VegetationDataset([area], scaler)[0]
        missing = sample["wx"][:, WX_MISSING] == 1
        assert missing.any() and (sample["wx"][:, WX_METEO][missing] == 0).all()
        assert torch.allclose(scaler.inverse_targets(sample["last"]), sample["last_raw"], atol=1e-6)

    def test_missing_target(self, area):
        area.target_mask[0, 1, 2] = True
        batch = collate([VegetationDataset([area], IdentityScaler())[0]])
        check_batch(batch)
        assert not batch["y_valid"][0, 1, 2] and batch["y_valid"].sum() == 8
        assert torch.isnan(batch["y"][0, 1, 2])

    def test_same_targets_as_the_evaluator(self, area, batch):
        """La tabella del valutatore è scritta da C: date, target e ancora devono coincidere."""
        table = targets_table(area, "train")
        assert batch["sample_id"] == list(dict.fromkeys(table["sample_id"]))
        np.testing.assert_allclose(batch["y_raw"].reshape(-1), table["y_raw"], rtol=1e-6)
        np.testing.assert_array_equal(batch["horizon_days"].repeat_interleave(3), table["horizon_days"])
        np.testing.assert_allclose(batch["last_raw"].repeat_interleave(3, 0).reshape(-1), table["last_raw"], rtol=1e-6)

    def test_requested_order_across_areas(self, tmp_path):
        areas = [make_area(tmp_path, "A", seed=1), make_area(tmp_path, "B", seed=2)]
        ids = ["train/B/3", "train/A/2", "train/B/0"]
        full, some = VegetationDataset(areas, IdentityScaler()), VegetationDataset(areas, IdentityScaler(), ids=ids)
        assert [some[i]["sample_id"] for i in range(3)] == ids
        for i, sample_id in enumerate(ids):
            expected = full[full.ids.index(sample_id)]
            assert all(torch.equal(some[i][k], expected[k]) for k in expected if k != "sample_id")

    @pytest.mark.parametrize("ids", [["train/29SND/9"], ["train/ZZZ/0"], ["id/29SND/0"], []])
    def test_wrong_ids_fail(self, area, ids):
        with pytest.raises(ContractError):
            VegetationDataset([area], IdentityScaler(), ids=ids)

    def test_irregular_window_fails(self, area):
        area.target_positions[1, 0] = 8
        with pytest.raises(ContractError, match="train/29SND/1"):
            VegetationDataset([area], IdentityScaler())


def reference(batch, b, r):
    wx, h, q = batch["wx"][b].double().numpy(), int(batch["history_len"][b]), int(batch["query_idx"][b, r])
    out = [*batch["veg"][b].tolist(), *batch["last"][b].tolist(), int(batch["horizon_days"][b, r]) / 30]
    out += wx[q, WX_FOURIER].tolist()
    parts = [wx[:h], wx[h:q + 1]]
    for part in parts:
        out += part[:, WX_FOURIER].mean(axis=0).tolist()
    for part in parts:
        columns = [[row[k] for row in part if row[14 + k] == 0] for k in range(8)]
        for f in (np.mean, np.std, min, max, lambda c: c[-1]):
            out += [float(f(c)) if c else 0.0 for c in columns]
        out += [len(c) / len(part) for c in columns]
    return np.array(out)


class TestAggregates:
    def test_names(self):
        assert N_AGGREGATES == len(set(AGGREGATE_NAMES)) == 136
        assert AGGREGATE_NAMES[-1] == f"future_{WEATHER_FEATURES[-1]}_{STATISTICS[-1]}"

    @pytest.mark.parametrize("source", ["dataset", "synthetic"])
    def test_equal_to_a_day_by_day_loop(self, batch, source):
        batch = batch if source == "dataset" else make_inputs()
        got = aggregate_at_queries(*inputs(batch))
        for b in range(got.shape[0]):
            for r in range(got.shape[1]):
                np.testing.assert_allclose(got[b, r], reference(batch, b, r), atol=2e-5)

    def test_weather_after_the_query_does_not_matter(self, batch):
        before = aggregate_at_queries(*inputs(batch))
        for r in range(3):
            changed = {**batch, "wx": batch["wx"].clone()}
            for b, q in enumerate(batch["query_idx"][:, r]):
                changed["wx"][b, q + 1:, :WX_IS_FUTURE] = 7.0
            after = aggregate_at_queries(*inputs(changed))
            assert torch.equal(after[:, : r + 1], before[:, : r + 1])

    def test_padding_does_not_matter(self, area):
        dataset = VegetationDataset([area], IdentityScaler())
        together = aggregate_at_queries(*inputs(collate([dataset[0], dataset[3]])))
        alone = aggregate_at_queries(*inputs(collate([dataset[3]])))
        assert torch.allclose(together[1], alone[0], atol=1e-6)

    def test_no_valid_value_gives_zero(self, batch):
        batch["wx"][..., WX_MISSING] = 1.0
        got = aggregate_at_queries(*inputs(batch))
        assert torch.isfinite(got).all() and (got[..., 40:] == 0).all()

    def test_past_only_keeps_history_and_calendar(self, batch):
        full = aggregate_at_queries(*inputs(batch))
        past = aggregate_at_queries(*inputs(batch), use_future_weather=False)
        assert torch.equal(past[..., :88], full[..., :88])  # 18+3+1+6+12 e i 48 della storia
        assert (past[..., 88:] == 0).all() and (full[..., 88:] != 0).any()

    def test_table_for_lightgbm(self, area, batch):
        table = aggregates_table(VegetationDataset([area], IdentityScaler()), batch_size=3)
        assert table.index.names == ["sample_id", "query"] and list(table.columns) == list(AGGREGATE_NAMES)
        np.testing.assert_allclose(table.loc[("train/29SND/2", 1)], aggregate_at_queries(*inputs(batch))[2, 1],
                                   atol=1e-6)

    def test_official_folder(self, tmp_path):
        area = make_area(tmp_path, "45.25")
        folder = tmp_path / "id"
        write_area(folder, "45.25", area.target, np.full((4, 3), 0.4))
        windows = targets_table(area, "id")
        table = features_for(IdentityScaler())(folder, windows)
        assert set(table.index.get_level_values("sample_id")) == set(windows["sample_id"])


class TestSparseIndices:
    def test_values_on_the_observed_days_only(self, area, batch):
        got = veg_daily_sparse(batch["veg"], batch["wx"], batch["wx_valid"])
        assert got.shape == (*batch["wx"].shape[:2], 6)
        for b in range(4):
            expected = np.zeros((got.shape[1], 6))
            expected[:, 3:] = 1
            for day in (0, 10, 20):
                expected[day] = [*area.history[b][day, VEGETATION], 0, 0, 0]
            np.testing.assert_allclose(got[b], expected, atol=1e-6)
