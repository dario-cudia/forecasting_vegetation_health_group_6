"""Test di causalità dei modelli ricorrenti (Roadmap §6, gate G4).

Una previsione per il giorno t può usare solo ciò che si sa fino a t. B aggiunge qui E3, E5 ed E6:
basta una voce in MODELS, i test sono gli stessi per tutti. Ogni test gira su CPU e su ogni GPU
disponibile (CUDA, MPS): la GRU su GPU usa un'altra implementazione.
"""
import pytest
import torch

from src.contracts import MODEL_INPUT_KEYS, ContractError
from src.device import batch_to_device
from src.models.gru import DualPathway
from tests import recurrent_inputs
from tests.accelerators import ALL_DEVICES
from tests.recurrent_inputs import StandInHead, make_inputs

MODELS = {
    "e4a": lambda: DualPathway(StandInHead(), use_future_weather=False),
    "e4b": lambda: DualPathway(StandInHead(), use_future_weather=True),
}


@pytest.fixture(params=ALL_DEVICES)
def device(request):
    return torch.device(request.param)


@pytest.fixture(params=MODELS)
def model(request, device):
    torch.manual_seed(0)
    return MODELS[request.param]().eval().to(device)


def run(model, batch):
    """Forward sul device del modello; i batch dei test nascono su CPU."""
    device = next(model.parameters()).device
    pred = recurrent_inputs.run(model, batch_to_device({k: batch[k] for k in MODEL_INPUT_KEYS}, device))
    assert pred.device.type == device.type
    return pred


def close(a, b):
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def scramble_after(batch, query):
    """Cambia tutto (meteo, Fourier, maschere, flag) nei giorni dopo la query indicata."""
    after = torch.arange(batch["wx"].shape[1])[None, :] > batch["query_idx"][:, query, None]
    noise = torch.randn_like(batch["wx"]) * 10
    return {**batch, "wx": torch.where(after[..., None], noise, batch["wx"])}


@pytest.mark.parametrize("query", [0, 1, 2])
def test_days_after_a_query_do_not_change_it(model, query):
    batch = make_inputs()
    got, base = run(model, scramble_after(batch, query)), run(model, batch)
    close(got[:, : query + 1], base[:, : query + 1])


def test_days_before_a_later_query_do_change_it(model):
    # controprova: senza questo, un modello che ignora la sequenza passerebbe il test sopra
    batch = make_inputs()
    got, base = run(model, scramble_after(batch, 0)), run(model, batch)
    assert not torch.allclose(got[:, 1:], base[:, 1:], atol=1e-3)


def test_padding_length_does_not_matter(model):
    batch = make_inputs()
    B, L, C = batch["wx"].shape
    longer = {
        **batch,
        "wx": torch.cat([batch["wx"], torch.zeros(B, 7, C)], dim=1),
        "wx_valid": torch.cat([batch["wx_valid"], torch.zeros(B, 7, dtype=torch.bool)], dim=1),
    }
    close(run(model, longer), run(model, batch))


def test_padding_content_does_not_matter(model):
    batch = make_inputs()
    dirty = torch.where(batch["wx_valid"][..., None], batch["wx"], torch.full_like(batch["wx"], 9.0))
    close(run(model, {**batch, "wx": dirty}), run(model, batch))


def test_window_alone_equals_window_in_a_batch(model):
    batch = make_inputs()
    full = run(model, batch)
    for i in range(3):
        n = int(batch["history_len"][i] + batch["future_len"][i])
        alone = {k: v[i : i + 1] for k, v in batch.items()}
        alone["wx"], alone["wx_valid"] = alone["wx"][:, :n], alone["wx_valid"][:, :n]
        close(run(model, alone), full[i : i + 1])


def test_other_queries_do_not_matter(model):
    batch = make_inputs()
    full = run(model, batch)
    for r in range(3):
        one = {**batch, "query_idx": batch["query_idx"][:, [r]], "horizon_days": batch["horizon_days"][:, [r]]}
        close(run(model, one), full[:, [r]])


def test_all_future_days_then_select_equals_direct_queries(model):
    # "gather dopo il forward": stessa risposta (Architettura §3.5)
    batch = {k: v[:1] for k, v in make_inputs().items()}
    history, future = int(batch["history_len"]), int(batch["future_len"])
    days = torch.arange(future)[None, :]
    dense = run(model, {**batch, "query_idx": history + days, "horizon_days": days + 1})
    close(dense[:, batch["query_idx"][0] - history], run(model, batch))


def test_query_on_padding_is_refused(model):
    batch = make_inputs()
    query_idx = batch["query_idx"].clone()
    query_idx[2, 2] = 30  # la finestra 2 ha 26 giorni reali
    with pytest.raises(ContractError, match="padding"):
        run(model, {**batch, "query_idx": query_idx})
