"""Test della scelta del device (src/device.py) e del contratto su GPU.

I test marcati `needs_cuda` girano solo con una GPU NVIDIA e una build CUDA di PyTorch;
altrove vengono saltati, così la suite resta verde anche su CPU e su Mac.
"""
import pytest
import torch

from src.contracts import MODEL_INPUT_KEYS, ContractError, check_batch, check_model_output, gather_days
from src.device import batch_to_device, resolve_device
from src.fakes.models import DummyPersistence
from tests.test_contracts import make_batch

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="serve una GPU con PyTorch CUDA")


def set_available(monkeypatch, cuda, mps):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


class TestResolveDevice:
    def test_auto_prefers_cuda(self, monkeypatch):
        set_available(monkeypatch, cuda=True, mps=True)
        assert resolve_device() == torch.device("cuda")

    def test_auto_uses_mps_without_cuda(self, monkeypatch):
        set_available(monkeypatch, cuda=False, mps=True)
        assert resolve_device("auto") == torch.device("mps")

    def test_auto_falls_back_to_cpu_with_a_warning(self, monkeypatch):
        set_available(monkeypatch, cuda=False, mps=False)
        with pytest.warns(RuntimeWarning, match="CPU"):
            assert resolve_device("auto") == torch.device("cpu")

    def test_explicit_cuda_never_falls_back(self, monkeypatch):
        set_available(monkeypatch, cuda=False, mps=False)
        with pytest.raises(RuntimeError, match="CUDA"):
            resolve_device("cuda")

    def test_explicit_cpu_wins_over_available_cuda(self, monkeypatch):
        set_available(monkeypatch, cuda=True, mps=False)
        assert resolve_device("cpu") == torch.device("cpu")

    def test_unknown_name_rejected(self):
        with pytest.raises(ValueError, match="gpu"):
            resolve_device("gpu")


class TestBatchToDevice:
    def test_moves_every_tensor_and_keeps_sample_id(self):
        # il device "meta" permette di verificare lo spostamento anche senza GPU
        batch = make_batch()
        moved = batch_to_device(batch, torch.device("meta"))
        assert set(moved) == set(batch)
        assert all(v.device.type == "meta" for k, v in moved.items() if k != "sample_id")
        assert moved["sample_id"] == batch["sample_id"]

    def test_original_batch_unchanged(self):
        batch = make_batch()
        batch_to_device(batch, torch.device("meta"))
        assert batch["wx"].device.type == "cpu"


@needs_cuda
class TestContractOnCuda:
    @pytest.fixture
    def batch(self):
        return batch_to_device(make_batch(), resolve_device("cuda"))

    def test_valid_batch_passes(self, batch):
        check_batch(batch)

    def test_padding_error_still_detected(self, batch):
        batch["wx_valid"][1, 10] = True
        with pytest.raises(ContractError, match="wx_valid"):
            check_batch(batch)

    def test_gather_days_matches_cpu(self, batch):
        got = gather_days(batch["wx"], batch["query_idx"], batch["wx_valid"])
        assert got.device.type == "cuda"
        expected = gather_days(batch["wx"].cpu(), batch["query_idx"].cpu(), batch["wx_valid"].cpu())
        torch.testing.assert_close(got.cpu(), expected)

    def test_model_trains_one_step_on_cuda(self, batch):
        model = DummyPersistence().to("cuda")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        pred = model(**{k: batch[k] for k in MODEL_INPUT_KEYS})
        assert pred.device.type == "cuda"
        check_model_output(pred, batch)
        (pred[..., 1] - batch["y"]).abs().mean().backward()
        optimizer.step()
        assert model.shift.device.type == "cuda"
        assert not torch.equal(model.shift.detach(), torch.zeros_like(model.shift))
