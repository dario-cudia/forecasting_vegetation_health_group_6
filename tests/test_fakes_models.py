"""Test di F-MODEL.1 `DummyPersistence` (src/fakes/models.py), owner C.

Il fake deve passare gli stessi controlli di contratto dei modelli veri.
"""
import torch

from src.contracts import MODEL_INPUT_KEYS, QuantileModel, check_model_output
from src.fakes.models import DummyPersistence
from tests.test_contracts import make_batch


def run(model, batch):
    return model(**{k: batch[k] for k in MODEL_INPUT_KEYS})


def test_satisfies_quantile_model_protocol():
    assert isinstance(DummyPersistence(), QuantileModel)


def test_output_passes_contract_check():
    batch = make_batch()
    check_model_output(run(DummyPersistence(), batch), batch)


def test_median_is_last_for_every_query():
    batch = make_batch()
    pred = run(DummyPersistence(), batch)
    R = batch["query_idx"].shape[1]
    expected = batch["last"][:, None, :].expand(-1, R, -1)
    torch.testing.assert_close(pred[..., 1], expected)


def test_fixed_offsets_around_median():
    batch = make_batch()
    pred = run(DummyPersistence(offset=0.05), batch)
    torch.testing.assert_close(pred[..., 0], pred[..., 1] - 0.05)
    torch.testing.assert_close(pred[..., 2], pred[..., 1] + 0.05)


def test_trainable_so_a_training_loop_can_step():
    # B prova il loop su questo modello: serve almeno un parametro con gradiente.
    model = DummyPersistence()
    batch = make_batch()
    params = list(model.parameters())
    assert params, "nessun parametro: torch.optim rifiuterebbe il modello"
    loss = (run(model, batch)[..., 1] - batch["y"]).abs().mean()
    loss.backward()
    assert all(p.grad is not None for p in params)
