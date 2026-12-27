"""Test dello scaler (src/data/scaling.py), scritto da C in prestito da A.

Architettura §2.2, Roadmap §3.3: statistiche di popolazione sui soli valori validi del fit,
meteo con arcsinh, indici storici e target lineari, due inverse distinte, nessun leakage.
"""
import json
import math

import numpy as np
import pytest
import torch

from src.contracts import INDICES, ContractError, TargetScaler
from src.data.scaling import WEATHER_FEATURES, Scaler, fit_scaler, load_scaler
from src.evaluate import Area, read_area, sample_ids
from src.files import hash_ids, hash_split
from src.metrics import TARGET_NAMES
from tests.accelerators import ACCELERATORS
from tests.area_files import FEATURE_NAMES, write_area

N_FEAT = len(FEATURE_NAMES)
VEG = slice(18, 21)
SPLIT_HASH = "abc123"
FIT_IDS = ["train/29SND/0", "train/29SND/1"]  # finestre della fixture `scaler`


def objects(items):
    out = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        out[i] = item
    return out


def make_area(name="29SND", lengths=(4, 6), seed=0, scale=1.0, feature_names=None):
    """Area in memoria con storie di lunghezza diversa, buchi nel meteo e indici ogni 2 giorni."""
    rng = np.random.default_rng(seed)
    history, masks = [], []
    for days in lengths:
        h = (scale * rng.normal(3.0, 2.0, size=(days, N_FEAT))).astype(np.float32)
        m = np.zeros((days, N_FEAT), dtype=bool)
        m[1::2, VEG] = True
        m[0, 3] = True  # un giorno di pioggia mancante
        h[m] = np.nan
        history.append(h)
        masks.append(m)
    n = len(lengths)
    return Area(
        name=name,
        feature_names=list(FEATURE_NAMES if feature_names is None else feature_names),
        history=objects(history),
        history_mask=objects(masks),
        history_timestamps=objects([[] for _ in lengths]),
        target=(scale * rng.normal(0.5, 0.2, size=(n, 3, 3))).astype(np.float32),
        target_mask=np.zeros((n, 3, 3), dtype=bool),
        target_timestamps=np.empty((n, 3), dtype=object),
    )


def fit(areas, ids=None, **kwargs):
    if ids is None:
        ids = [s for a in areas for s in sample_ids(a, "train")]
    return fit_scaler(areas, ids, split_hash=SPLIT_HASH, **kwargs)


@pytest.fixture
def scaler():
    return fit([make_area()])


class TestStatistics:
    def test_weather_mean_and_population_variance_over_valid_history(self, scaler):
        area = make_area()
        rows = np.concatenate(list(area.history)).astype(np.float64)
        for k in range(8):
            values = rows[np.isfinite(rows[:, k]), k]
            assert scaler.weather.count[k] == values.size
            assert scaler.weather.mean[k] == pytest.approx(values.mean(), rel=1e-12)
            assert scaler.weather.var[k] == pytest.approx(values.var(ddof=0), rel=1e-12)

    def test_vegetation_uses_only_real_observations(self, scaler):
        rows = np.concatenate(list(make_area().history)).astype(np.float64)[:, VEG]
        assert scaler.vegetation.count == (5, 5, 5)  # giorni 0,2 e 0,2,4
        np.testing.assert_allclose(scaler.vegetation.mean, np.nanmean(rows, axis=0), rtol=1e-12)
        np.testing.assert_allclose(scaler.vegetation.var, np.nanvar(rows, axis=0), rtol=1e-12)

    def test_target_statistics_pool_the_three_steps(self, scaler):
        y = make_area().target.astype(np.float64).reshape(-1, 3)
        assert scaler.target.count == (6, 6, 6)
        np.testing.assert_allclose(scaler.target.mean, y.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(scaler.target.var, y.var(axis=0), rtol=1e-12)

    def test_masked_values_are_ignored_even_when_finite(self):
        clean, dirty = make_area(), make_area()
        dirty.history[0][0, 3] = 1e6  # mascherato: un numero lì non deve contare
        clean.target_mask[0, 0, 0] = dirty.target_mask[0, 0, 0] = True
        dirty.target[0, 0, 0] = 1e6
        assert fit([dirty]) == fit([clean])

    def test_unmasked_non_finite_values_are_ignored(self):
        masked, unmasked = make_area(), make_area()
        masked.history[1][2, 0] = np.nan
        masked.history_mask[1][2, 0] = True
        unmasked.history[1][2, 0] = np.inf
        assert fit([unmasked]) == fit([masked])

    def test_merge_over_areas_matches_single_pass(self):
        areas = [make_area("29SND", seed=1), make_area("31TBF", lengths=(9,), seed=2, scale=50.0)]
        got = fit(areas)
        rows = np.concatenate([h for a in areas for h in a.history]).astype(np.float64)
        np.testing.assert_allclose(got.weather.mean, np.nanmean(rows[:, :8], axis=0), rtol=1e-12)
        np.testing.assert_allclose(got.weather.var, np.nanvar(rows[:, :8], axis=0), rtol=1e-12)

    def test_columns_are_found_by_name_not_position(self):
        area = make_area()
        order = np.random.default_rng(3).permutation(N_FEAT)
        shuffled = make_area(feature_names=[FEATURE_NAMES[i] for i in order])
        for i in range(2):
            shuffled.history[i] = area.history[i][:, order]
            shuffled.history_mask[i] = area.history_mask[i][:, order]
        assert fit([shuffled]) == fit([area])

    def test_column_without_valid_values_fails_with_its_name(self):
        area = make_area()
        for m in area.history_mask:
            m[:, 4] = True
        with pytest.raises(ContractError, match="pressure"):
            fit([area])


class TestNoLeakage:
    def test_windows_outside_the_fit_do_not_change_anything(self):
        ids = ["train/29SND/0"]
        area, tampered = make_area(), make_area()
        tampered.history[1][:] = 1e6
        tampered.target[1] = 1e6
        other_tile = make_area("30UYV", seed=9, scale=100.0)
        assert fit([tampered, other_tile], ids) == fit([area], ids)

    def test_windows_of_the_official_splits_are_refused(self):
        area = make_area()
        with pytest.raises(ContractError, match="ood-s"):
            fit([area], ["train/29SND/0", "ood-s/29SND/1"])

    def test_fit_window_missing_from_the_areas_fails(self):
        with pytest.raises(ContractError, match="train/29SND/7"):
            fit([make_area()], ["train/29SND/0", "train/29SND/7"])

    def test_duplicated_ids_fail(self):
        with pytest.raises(ContractError, match="duplicat"):
            fit([make_area()], ["train/29SND/0", "train/29SND/0"])

    def test_same_area_twice_fails(self):
        with pytest.raises(ContractError, match="29SND"):
            fit([make_area(), make_area()], ["train/29SND/0"])

    def test_empty_fit_fails(self):
        with pytest.raises(ContractError, match="fit"):
            fit([make_area()], [])


class TestTransforms:
    def test_satisfies_the_contract(self, scaler):
        assert isinstance(scaler, TargetScaler)

    def test_weather_is_standardized_then_arcsinh(self, scaler):
        x = torch.tensor([[1.0, -2.0, 30.0, 0.0, 5.0, 6.0, 7.0, 8.0]], dtype=torch.float64)
        got = scaler.transform_weather(x)
        for k in range(8):
            z = (x[0, k].item() - scaler.weather.mean[k]) / math.sqrt(scaler.weather.var[k] + 1e-5)
            assert got[0, k].item() == pytest.approx(math.asinh(z), rel=1e-9)

    def test_vegetation_and_targets_are_linear_with_their_own_statistics(self, scaler):
        x = torch.tensor([0.2, 0.4, 0.9], dtype=torch.float64)
        for got, stats in ((scaler.transform_vegetation(x), scaler.vegetation),
                           (scaler.transform_targets(x), scaler.target)):
            expected = [(x[k].item() - stats.mean[k]) / math.sqrt(stats.var[k] + 1e-5) for k in range(3)]
            np.testing.assert_allclose(got.numpy(), expected, rtol=1e-9)

    def test_weather_transform_follows_the_config_name(self):
        linear = fit([make_area()], weather_transform="standardization")
        default = fit([make_area()])
        x = torch.randn(5, 8, dtype=torch.float64)
        torch.testing.assert_close(torch.asinh(linear.transform_weather(x)), default.transform_weather(x))

    def test_unknown_transform_rejected(self):
        with pytest.raises(ValueError, match="minmax"):
            fit([make_area()], weather_transform="minmax")

    def test_float32_in_float32_out(self, scaler):
        assert scaler.transform_targets(torch.rand(2, 3, 3)).dtype == torch.float32

    def test_missing_values_stay_missing(self, scaler):
        # lo zero-fill spetta al dataset, dopo la trasformazione e con la maschera
        x = torch.tensor([0.1, float("nan"), 0.3])
        assert torch.isnan(scaler.transform_targets(x)).tolist() == [False, True, False]

    def test_constant_column_stays_finite(self):
        area = make_area()
        for h in area.history:
            h[:, 0] = 0.0  # il vento è sempre zero in alcuni tile
        got = fit([area]).transform_weather(torch.zeros(1, 8))
        assert got[0, 0] == 0.0
        assert torch.isfinite(got).all()

    @pytest.mark.parametrize("method", ["transform_vegetation", "transform_targets", "inverse_targets"])
    def test_index_must_be_on_the_last_axis(self, scaler, method):
        with pytest.raises(ContractError, match="asse"):
            getattr(scaler, method)(torch.rand(3, 4))

    def test_weather_needs_eight_columns(self, scaler):
        with pytest.raises(ContractError, match="asse"):
            scaler.transform_weather(torch.rand(4, 23))


class TestInverse:
    def test_targets_round_trip(self, scaler):
        y = torch.rand(5, 3, 3)
        torch.testing.assert_close(scaler.inverse_targets(scaler.transform_targets(y)), y)

    def test_round_trip_with_extreme_values(self, scaler):
        y = torch.tensor([[-1e4, 0.0, 1e4]], dtype=torch.float64)
        torch.testing.assert_close(scaler.inverse_targets(scaler.transform_targets(y)), y)

    def test_predictions_use_the_index_on_the_second_last_axis(self, scaler):
        # 3 indici × 3 quantili: con l'asse sbagliato il broadcasting darebbe numeri plausibili
        pred = torch.randn(4, 3, 3, 3, dtype=torch.float64)
        got = scaler.inverse_predictions(pred)
        for q in range(3):
            torch.testing.assert_close(got[..., q], scaler.inverse_targets(pred[..., q]))

    def test_predictions_with_a_different_number_of_quantiles(self, scaler):
        assert scaler.inverse_predictions(torch.randn(2, 3, 3, 5)).shape == (2, 3, 3, 5)

    def test_predictions_with_the_wrong_axis_fail(self, scaler):
        with pytest.raises(ContractError, match="asse"):
            scaler.inverse_predictions(torch.randn(2, 3, 5, 3))

    def test_inverse_keeps_quantiles_ordered(self, scaler):
        pred = torch.sort(torch.randn(50, 3, 3, 3), dim=-1).values
        out = scaler.inverse_predictions(pred)
        assert (out[..., 1:] >= out[..., :-1]).all()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="serve una GPU con PyTorch CUDA")
    def test_works_on_cuda(self, scaler):
        y = torch.rand(5, 3, 3)
        out = scaler.inverse_targets(scaler.transform_targets(y.to("cuda")))
        assert out.device.type == "cuda"
        torch.testing.assert_close(out.cpu(), y)


@pytest.mark.parametrize("accelerator", ACCELERATORS)
@pytest.mark.parametrize("method, shape", [
    ("transform_weather", (4, 6, 8)),
    ("transform_vegetation", (4, 3)),
    ("transform_targets", (4, 3, 3)),
    ("inverse_targets", (4, 3, 3)),
    ("inverse_predictions", (4, 3, 3, 3)),
])
def test_every_transform_matches_cpu_on_accelerator(scaler, method, shape, accelerator):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(0))
    got = getattr(scaler, method)(x.to(accelerator))
    assert (got.device.type, got.dtype) == (accelerator, torch.float32)
    torch.testing.assert_close(got.cpu(), getattr(scaler, method)(x))


class TestFile:
    def test_save_and_load_give_the_same_scaler(self, scaler, tmp_path):
        path = tmp_path / "runs" / "scaler_fit.json"
        scaler.save(path)
        assert load_scaler(path, split_hash=SPLIT_HASH, fit_ids_hash=hash_ids(FIT_IDS)) == scaler
        assert [p.name for p in path.parent.iterdir()] == ["scaler_fit.json"]  # nessun file temporaneo

    def test_file_is_readable_and_complete(self, scaler, tmp_path):
        scaler.save(tmp_path / "s.json")
        data = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
        assert data["split_hash"] == SPLIT_HASH
        assert data["eps"] == 1e-5
        assert data["n_windows"] == 2
        assert data["weather"]["names"] == list(WEATHER_FEATURES)
        assert data["weather"]["transform"] == "standardization_arcsinh"
        assert data["target"]["names"] == TARGET_NAMES
        assert set(data["target"]) == {"names", "transform", "mean", "var", "count"}

    def test_scaler_of_another_split_is_refused(self, scaler, tmp_path):
        scaler.save(tmp_path / "s.json")
        with pytest.raises(ContractError, match="split"):
            load_scaler(tmp_path / "s.json", split_hash="altro", fit_ids_hash=hash_ids(FIT_IDS))

    def test_scaler_of_other_windows_is_refused(self, scaler, tmp_path):
        # Tuning e refit hanno lo stesso splits.json: li distinguono solo le finestre usate.
        scaler.save(tmp_path / "s.json")
        with pytest.raises(ContractError, match="finestre"):
            load_scaler(tmp_path / "s.json", split_hash=SPLIT_HASH, fit_ids_hash=hash_ids([*FIT_IDS, "train/30TXQ/0"]))

    def test_official_scaler_json_is_refused(self, tmp_path):
        # formato degli scaler.json distribuiti con i dati: vietati nel protocollo
        path = tmp_path / "scaler.json"
        path.write_text(json.dumps({"mode": "standardization_arcsinh", "eps": 1e-5, "mean": [0.0]}))
        with pytest.raises(ContractError, match="scaler.json"):
            load_scaler(path, split_hash=SPLIT_HASH, fit_ids_hash=hash_ids(FIT_IDS))


def test_hash_ids_identifies_the_set_of_windows():
    # L'elenco può arrivare in un altro ordine; una finestra in più è un altro fit.
    assert hash_ids(FIT_IDS) == hash_ids([*FIT_IDS[::-1], FIT_IDS[0]])
    assert hash_ids(FIT_IDS) != hash_ids([*FIT_IDS, "train/30TXQ/0"])


def test_scaler_and_baselines_hash_the_windows_in_the_same_way(scaler):
    assert scaler.fit_ids_hash == hash_ids(FIT_IDS) == hash_ids([*FIT_IDS[::-1], FIT_IDS[0]])


class TestHashSplit:
    def test_ignores_key_order_but_not_content(self):
        a = {"seed": 42, "fit": ["train/29SND/0", "train/29SND/1"]}
        assert hash_split(a) == hash_split({"fit": ["train/29SND/0", "train/29SND/1"], "seed": 42})
        assert hash_split(a) != hash_split({**a, "seed": 43})


def test_fits_on_areas_read_from_disk(tmp_path):
    target = np.random.default_rng(0).uniform(0.1, 0.9, size=(3, 3, 3))
    area = read_area(write_area(tmp_path, "29SND", target, last=np.full((3, 3), 0.5)))
    got = fit([area])
    assert isinstance(got, Scaler)
    assert got.n_windows == 3
    np.testing.assert_allclose(got.target.mean, target.reshape(-1, 3).mean(axis=0), rtol=1e-6)
    assert len(got.vegetation.mean) == len(INDICES)
