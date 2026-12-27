"""Test di E4a/E4b (src/models/gru.py), scritti da C in prestito da B. Esperimenti §4."""
import pytest
import torch
from torch import nn

from src.contracts import WX_FOURIER, WX_IS_FUTURE, WX_METEO, WX_MISSING, QuantileModel, check_batch, check_model_output
from src.device import batch_to_device
from src.models.gru import DualPathway, mask_future_weather
from tests.accelerators import ACCELERATORS
from tests.recurrent_inputs import StandInHead, make_inputs, run


def build(use_future_weather, seed=0, **kwargs):
    torch.manual_seed(seed)
    return DualPathway(StandInHead(), use_future_weather=use_future_weather, **kwargs).eval()


both = pytest.mark.parametrize("future", [False, True], ids=["e4a", "e4b"])


def test_inputs_respect_the_contract():
    check_batch(make_inputs())


@both
class TestContract:
    def test_output(self, future):
        model, batch = build(future), make_inputs()
        assert isinstance(model, QuantileModel)
        check_model_output(run(model, batch), batch)

    def test_single_window_and_single_query(self, future):
        batch = make_inputs()
        one = {k: v[:1] for k, v in batch.items()}
        one["query_idx"], one["horizon_days"] = one["query_idx"][:, :1], one["horizon_days"][:, :1]
        assert run(build(future), one).shape == (1, 1, 3, 3)

    def test_inputs_are_not_modified(self, future):
        batch = make_inputs()
        before = batch["wx"].clone()
        run(build(future), batch)
        assert torch.equal(batch["wx"], before)

    @pytest.mark.parametrize(
        "accelerator",
        [
            pytest.param(
                "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA non disponibile")
            ),
            pytest.param(
                "mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS non disponibile")
            ),
        ],
    )
    def test_accelerator_matches_cpu(self, future, accelerator):
        model, batch = build(future), make_inputs()
        expected = run(model, batch)
        device = torch.device(accelerator)
        got = run(model.to(device), batch_to_device(batch, device))
        assert got.device.type == accelerator
        torch.testing.assert_close(got.cpu(), expected, atol=1e-5, rtol=1e-4)


class TestArchitecture:
    def test_dimensions_of_the_two_branches(self):
        encoded = build(True).encode(*(make_inputs()[k] for k in ("veg", "wx", "wx_valid")))
        assert encoded.slow.shape == (3, 64)
        assert encoded.states.shape == (3, 32, 64)

    def test_gru_is_single_layer_unidirectional_with_the_expected_size(self):
        gru = build(True).gru
        assert (gru.num_layers, gru.bidirectional) == (1, False)
        assert sum(p.numel() for p in gru.parameters()) == 17_088  # Architettura §3.6

    def test_e4a_and_e4b_start_from_identical_weights(self):
        # H4 misura solo il meteo futuro: stessi parametri, stessa inizializzazione a parità di seed
        a, b = build(False).state_dict(), build(True).state_dict()
        assert a.keys() == b.keys()
        assert all(torch.equal(a[k], b[k]) for k in a)

    def test_sizes_come_from_the_config(self):
        torch.manual_seed(0)
        model = DualPathway(StandInHead(48), use_future_weather=True, veg_hidden=16, gru_hidden=32,
                            horizon_dim=8, shared_hidden=48, dropout=0.0)
        batch = make_inputs()
        check_model_output(run(model, batch), batch)
        assert model.gru.hidden_size == 32

    def test_dropout_only_in_training(self):
        model, batch = build(True, dropout=0.5), make_inputs()
        assert torch.equal(run(model, batch), run(model, batch))
        model.train()
        assert not torch.equal(run(model, batch), run(model, batch))

    def test_lead_time_reaches_the_head(self):
        model, batch = build(True), make_inputs()
        later = {**batch, "horizon_days": batch["horizon_days"] + 30}
        assert not torch.allclose(run(model, batch), run(model, later))

    @both
    def test_every_parameter_gets_a_gradient(self, future):
        model, batch = build(future), make_inputs()
        (run(model, batch) - batch["y"][..., None]).abs().mean().backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and p.grad.abs().sum() > 0, name


@both
@pytest.mark.parametrize("accelerator", ACCELERATORS)
class TestTrainingOnAccelerator:
    """Su CUDA il backward della GRU esiste solo in train(): qui dropout=0 lo rende confrontabile."""

    def gradients(self, future, device):
        model = build(future, dropout=0.0).train().to(device)
        batch = batch_to_device(make_inputs(), torch.device(device))
        (run(model, batch) - batch["y"][..., None]).square().mean().backward()
        return {name: p.grad for name, p in model.named_parameters()}

    def test_gradients_match_cpu(self, future, accelerator):
        got, expected = self.gradients(future, accelerator), self.gradients(future, "cpu")
        for name, grad in got.items():
            assert grad.device.type == accelerator, name
            assert grad.abs().sum() > 0, name
            torch.testing.assert_close(
                grad.cpu(), expected[name], atol=1e-5, rtol=1e-3, msg=lambda m, n=name: f"{n}: {m}"
            )

    def test_loss_goes_down(self, future, accelerator):
        model = build(future).train().to(accelerator)
        batch = batch_to_device(make_inputs(), torch.device(accelerator))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        losses = []
        for _ in range(30):
            optimizer.zero_grad()
            loss = (run(model, batch) - batch["y"][..., None]).square().mean()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        assert losses[-1] < 0.5 * losses[0]
        check_model_output(run(model.eval(), batch), batch)


class TestMaskFutureWeather:
    def test_only_future_meteo_and_flags_change(self):
        wx = make_inputs()["wx"]
        out = mask_future_weather(wx)
        future = wx[..., WX_IS_FUTURE] == 1
        assert (out[future][:, WX_METEO] == 0).all()
        assert (out[future][:, WX_MISSING] == 1).all()
        assert torch.equal(out[~future], wx[~future])
        assert torch.equal(out[..., WX_FOURIER], wx[..., WX_FOURIER])
        assert torch.equal(out[..., WX_IS_FUTURE], wx[..., WX_IS_FUTURE])


class TestFutureWeather:
    def future_changed(self, batch):
        wx = batch["wx"].clone()
        future = wx[..., WX_IS_FUTURE] == 1
        changed = wx[future]
        changed[:, WX_METEO] += 5.0
        changed[:, WX_MISSING] = 1 - changed[:, WX_MISSING]
        wx[future] = changed
        return {**batch, "wx": wx}

    def test_e4a_never_sees_it(self):
        model, batch = build(False), make_inputs()
        assert torch.equal(run(model, batch), run(model, self.future_changed(batch)))

    def test_e4b_uses_it(self):
        model, batch = build(True), make_inputs()
        assert not torch.allclose(run(model, batch), run(model, self.future_changed(batch)))

    def test_e4a_is_e4b_with_future_weather_masked(self):
        batch = make_inputs()
        masked = {**batch, "wx": mask_future_weather(batch["wx"])}
        assert torch.equal(run(build(False), batch), run(build(True), masked))

    @both
    def test_past_weather_and_vegetation_are_used(self, future):
        model, batch = build(future), make_inputs()
        base = run(model, batch)
        wx = batch["wx"].clone()
        wx[:, 0, WX_METEO] += 5.0
        assert not torch.allclose(base, run(model, {**batch, "wx": wx}))
        assert not torch.allclose(base, run(model, {**batch, "veg": batch["veg"] + 1.0}))


def test_head_is_registered_as_a_submodule():
    # altrimenti l'optimizer e il checkpoint di B non vedrebbero i pesi della testa
    assert any(isinstance(m, StandInHead) for m in build(True).children())
    assert isinstance(build(True), nn.Module)
