"""Test delle config di E4a ed E4b (configs/): cambiano solo ciò che l'esperimento dichiara. Esperimenti §4."""
import pytest

from src.config import CONFIG_DIR, config_to_dict, load_config
from src.models.gru import DualPathway
from tests.recurrent_inputs import StandInHead


def flat(name):
    """Config risolta come {"sezione.chiave": valore}."""
    out = {}

    def visit(node, prefix):
        for key, value in node.items():
            if isinstance(value, dict):
                visit(value, f"{prefix}{key}.")
            else:
                out[prefix + key] = value

    visit(config_to_dict(load_config(CONFIG_DIR / name)), "")
    return out


def changes(old, new):
    old, new = flat(old), flat(new)
    return {k: new[k] for k in new if new[k] != old[k]}


def test_e4a_is_the_single_scale_model_without_future_weather():
    # Dati, split, preprocessing e training restano quelli comuni a tutti gli esperimenti.
    assert changes("base.yaml", "e4a_dual.yaml") == {
        "model.name": "dual_pathway",
        "model.use_future_weather": False,
        "model.scales": [1],
        "model.fusion": "none",
    }


def test_e4b_only_adds_future_weather():
    # H4 attribuisce la differenza al meteo futuro: nient'altro può cambiare.
    assert changes("e4a_dual.yaml", "e4b_dual_future.yaml") == {"model.use_future_weather": True}


@pytest.mark.parametrize("name", ["e4a_dual.yaml", "e4b_dual_future.yaml"])
def test_config_describes_the_implemented_model(name):
    # I default della classe sono l'architettura del protocollo: la config deve costruire lo stesso modello.
    m = load_config(CONFIG_DIR / name).model
    from_config = DualPathway(
        StandInHead(), use_future_weather=m.use_future_weather, veg_hidden=m.veg_hidden, gru_hidden=m.gru_hidden,
        horizon_dim=m.horizon_dim, shared_hidden=m.shared_hidden, dropout=m.dropout,
    )
    default = DualPathway(StandInHead(), use_future_weather=m.use_future_weather)
    assert str(from_config) == str(default)
    assert m.residual and not m.lateral
