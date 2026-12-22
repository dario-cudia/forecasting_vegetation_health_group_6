"""Test della testa a quantili condivisa di AgroMixer."""

import math

import pytest
import torch

from src.contracts import check_model_output
from src.models.quantile_head import NonCrossingQuantileHead


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("queries", [1, 3, 5])
@pytest.mark.parametrize("in_features", [128, 7])
def test_output_respects_contract(batch_size, queries, in_features):
    # Verifica che l'output rispetti il contratto previsto:
    # dimensioni corrette, valori finiti e quantili ordinati,
    # variando batch size, numero di query e numero di feature.
    head = NonCrossingQuantileHead(in_features=in_features)
    features = torch.randn(batch_size, queries, in_features)
    last = torch.randn(batch_size, 3)

    pred = head(features, last)

    check_model_output(pred, {"query_idx": torch.zeros(batch_size, queries, dtype=torch.long)})


@pytest.mark.parametrize("residual", [True, False], ids=["residual", "direct"])
def test_initial_median_and_offsets(residual):
    # Verifica che la mediana iniziale coincida con l'ultima
    # osservazione in modalità residuale e con zero in modalità diretta.
    # Controlla che entrambe le distanze iniziali siano pari a 0.5.
    head = NonCrossingQuantileHead(residual=residual)
    features = torch.randn(2, 4, 128)
    last = torch.tensor([[-2.0, 0.25, 1.0], [1.5, -0.5, 3.0]])

    q10, q50, q90 = head(features, last).unbind(dim=-1)

    expected_median = last[:, None, :].expand_as(q50) if residual else torch.zeros_like(q50)
    torch.testing.assert_close(q50, expected_median, rtol=0, atol=0)
    torch.testing.assert_close(q50 - q10, torch.full_like(q50, 0.5))
    torch.testing.assert_close(q90 - q50, torch.full_like(q50, 0.5))


def make_configured_head(residual=True):
    head = NonCrossingQuantileHead(in_features=2, residual=residual)
    with torch.no_grad():
        for index, linear in enumerate(head.heads, start=1):
            linear.weight.copy_(torch.tensor([[index, -1.0], [math.log(2.0), 0.0], [0.0, -math.log(2.0)]]))
            linear.bias.copy_(torch.tensor([0.5 * index, math.log(index), math.log(2.0 * index)]))
    return head


def test_direct_predictions_are_independent_of_last():
    # Verifica che, a parità di feature, modificare l'ultima
    # osservazione (last) non alteri le predizioni della testa diretta.
    head = make_configured_head(residual=False)
    features = torch.tensor([[[1.0, 2.0], [-1.0, 3.0]]])
    last = torch.tensor([[2.0, -1.0, 0.5]])

    torch.testing.assert_close(head(features, last), head(features, last + 10))


@pytest.mark.parametrize("residual", [True, False], ids=["residual", "direct"])
def test_quantile_formula_with_nonzero_parameters(residual):
    # Imposta pesi e bias noti e confronta i quantili prodotti
    # dalla rete con quelli calcolati matematicamente.
    # Verifica entrambe le modalità: diretta e residuale.
    head = make_configured_head(residual=residual)
    features = torch.tensor([[[1.0, 2.0], [-1.0, 3.0]]])
    last = torch.tensor([[2.0, -1.0, 0.5]])

    pred = head(features, last)

    median = torch.tensor([[[-0.5, 1.0, 2.5], [-3.5, -4.0, -4.5]]])
    if residual:
        median = median + last[:, None, :]
    # Valori di exp(a) ed exp(b) per le due query e i tre indici.
    lower_offset = torch.log1p(torch.tensor([[2.0, 4.0, 6.0], [0.5, 1.0, 1.5]]))
    upper_offset = torch.log1p(torch.tensor([[0.5, 1.0, 1.5], [0.25, 0.5, 0.75]]))
    expected = torch.stack([median - lower_offset, median, median + upper_offset], dim=-1)
    torch.testing.assert_close(pred, expected)
    check_model_output(pred, {"query_idx": torch.tensor([[0, 1]])})


@pytest.mark.parametrize("residual", [True, False], ids=["residual", "direct"])
def test_parameters_learn_and_updated_weights_pass_gradients_to_features(residual):
    # Verifica che i parametri possano apprendere anche partendo
    # da pesi nulli e che, dopo il primo aggiornamento,
    # i gradienti possano propagarsi verso le feature del backbone.
    head = NonCrossingQuantileHead(in_features=2, residual=residual)
    optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
    before = [parameter.detach().clone() for parameter in head.parameters()]
    features = torch.ones(1, 2, 2, requires_grad=True)
    last = torch.tensor([[0.5, -0.5, 1.0]])

    head(features, last).sum().backward()
    optimizer.step()

    for parameter, initial in zip(head.parameters(), before, strict=True):
        assert not torch.equal(parameter, initial)

    optimizer.zero_grad()
    features.grad = None
    head(features, last).sum().backward()

    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    assert torch.count_nonzero(features.grad) == features.numel()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS non disponibile")
        ),
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA non disponibile")),
    ],
)
def test_forward_backward_on_available_devices(device):
    # Verifica il corretto funzionamento di forward e backward
    # su CPU, MPS e CUDA, controllando che i gradienti siano finiti.
    # Salta i test relativi ai dispositivi non disponibili.
    head = make_configured_head().to(device)
    features = torch.ones(2, 3, 2, device=device, requires_grad=True)
    last = torch.zeros(2, 3, device=device)

    pred = head(features, last)
    assert pred.device == features.device
    check_model_output(pred, {"query_idx": torch.zeros(2, 3, dtype=torch.long, device=device)})
    pred.sum().backward()

    for tensor in (features, *head.parameters()):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


@pytest.mark.parametrize("residual", [True, False], ids=["residual", "direct"])
def test_adding_queries_preserves_prediction(residual):
    # Verifica l'indipendenza delle query nella Quantile Head:
    # aggiungere altre query non deve modificare la predizione
    # di una query già presente, a parità di feature.
    head = make_configured_head(residual=residual)
    # Crea una Quantile Head con pesi e bias deterministici
    # e non nulli, per verificare le formule matematiche
    # e il comportamento della testa dopo l'inizializzazione.
    features = torch.tensor([[[1.0, 2.0], [-1.0, 3.0], [2.0, -1.0], [0.5, 0.25]]])
    last = torch.tensor([[2.0, -1.0, 0.5]])

    single = head(features[:, 1:2], last)
    expanded = head(features, last)

    torch.testing.assert_close(single, expanded[:, 1:2])
