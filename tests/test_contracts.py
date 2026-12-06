"""Test del contratto comune (src/contracts.py).

BOZZA: da approvare in riunione. Se A o B cambiano il contratto, si aggiornano insieme
src/contracts.py e questi test.

Gli stessi controlli varranno per i fake e per i moduli reali: un modulo reale sostituisce
il suo fake solo se produce batch/predizioni che passano check_batch/check_predictions.
"""
import pandas as pd
import pytest
import torch

from src.contracts import (
    ContractError,
    QuantileModel,
    TargetScaler,
    check_batch,
    check_model_output,
    check_predictions,
    gather_days,
)


# ---------------------------------------------------------------------------
# Batch valido costruito a mano: 2 finestre di lunghezza diversa, padding in coda.
#   finestra 0: Th=5, Tf=6 -> 11 giorni reali; target alle posizioni future [0, 3, 5]
#   finestra 1: Th=4, Tf=5 ->  9 giorni reali + 2 di padding; posizioni future [1, 2, 4]
# query_idx = Th + pos  ->  [5, 8, 10] e [5, 6, 8]; L = 11
# ---------------------------------------------------------------------------
def make_batch():
    B, L, R = 2, 11, 3
    wx_valid = torch.zeros(B, L, dtype=torch.bool)
    wx_valid[0, :11] = True
    wx_valid[1, :9] = True
    wx = torch.zeros(B, L, 23)
    wx[0, 5:11, 22] = 1.0  # flag is_future sui giorni futuri
    wx[1, 4:9, 22] = 1.0
    wx[1, 9:, 14:22] = 1.0  # padding: meteo marcato mancante
    return {
        "veg": torch.randn(B, 18),
        "last": torch.randn(B, 3),
        "wx": wx,
        "wx_valid": wx_valid,
        "history_len": torch.tensor([5, 4]),
        "future_len": torch.tensor([6, 5]),
        "query_idx": torch.tensor([[5, 8, 10], [5, 6, 8]]),
        "horizon_days": torch.tensor([[1, 4, 6], [2, 3, 5]]),
        "y": torch.randn(B, R, 3),
        "y_valid": torch.ones(B, R, 3, dtype=torch.bool),
        "y_raw": torch.rand(B, R, 3),
        "last_raw": torch.rand(B, 3),
        "sample_id": ["train/29SND/0", "train/45.25/7"],
    }


class TestCheckBatch:
    def test_valid_batch_passes(self):
        check_batch(make_batch())

    def test_missing_key_rejected(self):
        b = make_batch()
        del b["horizon_days"]
        with pytest.raises(ContractError, match="horizon_days"):
            check_batch(b)

    def test_forbidden_extra_key_rejected(self):
        # future_noise permetterebbe di ricostruire il meteo reale: leakage
        b = make_batch()
        b["future_noise"] = torch.zeros(2, 11, 11)
        with pytest.raises(ContractError, match="future_noise"):
            check_batch(b)

    def test_wrong_feature_width_rejected(self):
        b = make_batch()
        b["veg"] = torch.randn(2, 17)
        with pytest.raises(ContractError, match="veg"):
            check_batch(b)

    def test_wrong_weather_channels_rejected(self):
        b = make_batch()
        b["wx"] = torch.zeros(2, 11, 22)
        with pytest.raises(ContractError, match="wx"):
            check_batch(b)

    def test_inconsistent_batch_size_rejected(self):
        b = make_batch()
        b["last"] = torch.randn(3, 3)
        with pytest.raises(ContractError, match="last"):
            check_batch(b)

    def test_sample_id_count_must_match_batch(self):
        b = make_batch()
        b["sample_id"] = ["train/29SND/0"]
        with pytest.raises(ContractError, match="sample_id"):
            check_batch(b)

    def test_integer_index_dtype_required(self):
        b = make_batch()
        b["query_idx"] = b["query_idx"].float()
        with pytest.raises(ContractError, match="query_idx"):
            check_batch(b)

    def test_mask_must_be_bool(self):
        b = make_batch()
        b["wx_valid"] = b["wx_valid"].float()
        with pytest.raises(ContractError, match="wx_valid"):
            check_batch(b)

    @pytest.mark.parametrize("key", ["veg", "last", "wx"])
    def test_model_inputs_must_be_finite(self, key):
        b = make_batch()
        b[key].view(-1)[0] = float("nan")
        with pytest.raises(ContractError, match=key):
            check_batch(b)

    def test_nan_target_allowed_only_where_invalid(self):
        b = make_batch()
        b["y"][1, 2, 0] = float("nan")
        b["y_raw"][1, 2, 0] = float("nan")
        b["y_valid"][1, 2, 0] = False
        check_batch(b)

    @pytest.mark.parametrize("key", ["y", "y_raw"])
    def test_nan_target_rejected_where_valid(self, key):
        b = make_batch()
        b[key][0, 1, 2] = float("nan")
        with pytest.raises(ContractError, match=key):
            check_batch(b)

    def test_last_raw_must_be_finite(self):
        b = make_batch()
        b["last_raw"][0, 0] = float("nan")
        with pytest.raises(ContractError, match="last_raw"):
            check_batch(b)

    def test_padding_only_at_the_tail(self):
        # un giorno non valido in mezzo alla sequenza reale = padding non in coda
        b = make_batch()
        b["wx_valid"][0, 3] = False
        with pytest.raises(ContractError, match="wx_valid"):
            check_batch(b)

    def test_valid_days_must_match_lengths(self):
        b = make_batch()
        b["future_len"] = torch.tensor([6, 4])  # dice 8 giorni reali, wx_valid ne ha 9
        with pytest.raises(ContractError, match="wx_valid"):
            check_batch(b)

    def test_query_on_padding_rejected(self):
        b = make_batch()
        b["query_idx"][1, 2] = 10  # finestra 1 ha giorni reali solo fino a 8
        with pytest.raises(ContractError, match="query_idx"):
            check_batch(b)

    def test_query_on_history_rejected(self):
        b = make_batch()
        b["query_idx"][0, 0] = 4  # giorno storico: non si prevede il passato
        with pytest.raises(ContractError, match="query_idx"):
            check_batch(b)

    def test_query_out_of_sequence_rejected(self):
        b = make_batch()
        b["query_idx"][0, 2] = 11  # L = 11, indici validi 0..10
        with pytest.raises(ContractError, match="query_idx"):
            check_batch(b)

    def test_queries_must_be_strictly_increasing(self):
        b = make_batch()
        b["query_idx"][0] = torch.tensor([5, 8, 8])
        with pytest.raises(ContractError, match="query_idx"):
            check_batch(b)

    def test_horizon_must_be_positive(self):
        b = make_batch()
        b["horizon_days"][1, 0] = 0
        with pytest.raises(ContractError, match="horizon_days"):
            check_batch(b)

    def test_target_shape_must_match_queries(self):
        b = make_batch()
        b["y"] = torch.randn(2, 2, 3)
        with pytest.raises(ContractError, match="y"):
            check_batch(b)


class TestGatherDays:
    # states[b, l, :] = [10*b + l, -(10*b + l)]: il valore dice da quale giorno viene
    @staticmethod
    def states():
        base = torch.tensor([[0.0, 1, 2, 3], [10, 11, 12, 13]])
        return torch.stack([base, -base], dim=-1)  # B=2, L=4, H=2

    def test_reads_requested_days(self):
        out = gather_days(self.states(), torch.tensor([[1, 3], [0, 2]]))
        want = torch.tensor([[[1.0, -1], [3, -3]], [[10, -10], [12, -12]]])
        assert torch.equal(out, want)

    def test_query_beyond_sequence_rejected(self):
        with pytest.raises(ContractError, match="query_idx"):
            gather_days(self.states(), torch.tensor([[1, 4], [0, 2]]))

    def test_negative_query_rejected(self):
        # un indice negativo in torch leggerebbe silenziosamente dalla fine della sequenza
        with pytest.raises(ContractError, match="query_idx"):
            gather_days(self.states(), torch.tensor([[1, 3], [-1, 2]]))

    def test_query_on_padding_rejected_when_mask_given(self):
        valid = torch.tensor([[True, True, True, True], [True, True, True, False]])
        with pytest.raises(ContractError, match="query_idx"):
            gather_days(self.states(), torch.tensor([[1, 3], [0, 3]]), valid=valid)

    def test_gradient_reaches_only_requested_days(self):
        s = self.states().requires_grad_()
        gather_days(s, torch.tensor([[1, 3], [0, 2]])).sum().backward()
        touched = s.grad.abs().sum(-1) > 0
        assert touched.tolist() == [[False, True, False, True], [True, False, True, False]]


# Tabella di una finestra: 3 query x 3 indici = 9 righe, valori scritti a mano.
def make_table():
    rows = []
    dates = ["2018-06-23", "2018-07-03", "2018-07-08"]
    horizons = [5, 15, 20]
    for q in range(3):
        for k, name in enumerate(["NDVI", "GNDVI", "EVI"]):
            rows.append({
                "run_id": "e0a_42", "sample_id": "train/32TPS/0", "query": q, "index": name,
                "target_date": dates[q], "horizon_days": horizons[q],
                "q10": 0.40, "q50": 0.50, "q90": 0.60,
                "y_raw": 0.55, "y_valid": True, "last_raw": 0.50,
            })
    return pd.DataFrame(rows)


class TestCheckPredictions:
    def test_valid_table_passes(self):
        check_predictions(make_table())

    def test_missing_column_rejected(self):
        with pytest.raises(ContractError, match="last_raw"):
            check_predictions(make_table().drop(columns="last_raw"))

    def test_extra_column_rejected(self):
        t = make_table()
        t["q95"] = 0.7
        with pytest.raises(ContractError, match="q95"):
            check_predictions(t)

    def test_duplicate_key_rejected(self):
        t = make_table()
        t.loc[1, "index"] = "NDVI"  # due righe (e0a_42, train/32TPS/0, 0, NDVI)
        with pytest.raises(ContractError, match="duplicat"):
            check_predictions(t)

    def test_unknown_index_rejected(self):
        t = make_table()
        t.loc[0, "index"] = "NDWI"
        with pytest.raises(ContractError, match="index"):
            check_predictions(t)

    def test_negative_query_rejected(self):
        t = make_table()
        t.loc[0, "query"] = -1
        with pytest.raises(ContractError, match="query"):
            check_predictions(t)

    def test_crossing_quantiles_rejected(self):
        t = make_table()
        t.loc[4, "q10"] = 0.51  # q10 > q50
        with pytest.raises(ContractError, match="ordinat"):
            check_predictions(t)

    def test_equal_quantiles_allowed(self):
        t = make_table()
        t.loc[4, ["q10", "q50", "q90"]] = 0.5
        check_predictions(t)

    def test_non_finite_quantile_rejected(self):
        t = make_table()
        t.loc[2, "q90"] = float("inf")
        with pytest.raises(ContractError, match="q90"):
            check_predictions(t)

    def test_missing_target_allowed_only_where_invalid(self):
        t = make_table()
        t.loc[3, "y_raw"] = float("nan")
        t.loc[3, "y_valid"] = False
        check_predictions(t)

    def test_missing_target_rejected_where_valid(self):
        t = make_table()
        t.loc[3, "y_raw"] = float("nan")
        with pytest.raises(ContractError, match="y_raw"):
            check_predictions(t)

    def test_target_date_must_be_iso(self):
        t = make_table()
        t.loc[0, "target_date"] = "23/06/2018"
        with pytest.raises(ContractError, match="target_date"):
            check_predictions(t)

    def test_horizon_must_be_positive(self):
        t = make_table()
        t.loc[0, "horizon_days"] = 0
        with pytest.raises(ContractError, match="horizon_days"):
            check_predictions(t)


class TestCheckModelOutput:
    # uscita B=2, R=3: q10 = 0.4, q50 = 0.5, q90 = 0.6 ovunque
    @staticmethod
    def pred():
        return torch.tensor([0.4, 0.5, 0.6]).expand(2, 3, 3, 3).clone()

    def test_valid_output_passes(self):
        check_model_output(self.pred(), make_batch())

    def test_wrong_number_of_queries_rejected(self):
        with pytest.raises(ContractError, match="shape"):
            check_model_output(self.pred()[:, :2], make_batch())

    def test_missing_quantile_axis_rejected(self):
        with pytest.raises(ContractError, match="shape"):
            check_model_output(self.pred()[..., 1], make_batch())

    def test_non_finite_output_rejected(self):
        p = self.pred()
        p[1, 0, 2, 1] = float("nan")
        with pytest.raises(ContractError, match="finit"):
            check_model_output(p, make_batch())

    def test_crossing_quantiles_rejected(self):
        p = self.pred()
        p[0, 2, 1, 2] = 0.45  # q90 < q50
        with pytest.raises(ContractError, match="ordinat"):
            check_model_output(p, make_batch())


class TestProtocols:
    def test_model_with_forward_satisfies_protocol(self):
        class M:
            def forward(self, veg, last, wx, wx_valid, query_idx, horizon_days):
                return None
        assert isinstance(M(), QuantileModel)

    def test_object_without_forward_is_not_a_model(self):
        class NotAModel:
            def predict(self, x):
                return x
        assert not isinstance(NotAModel(), QuantileModel)

    def test_scaler_needs_both_inverses(self):
        # inverse_predictions esiste separato da inverse_targets per non sbagliare l'asse
        # dell'indice (-1 senza quantili, -2 con quantili)
        class OnlyTargets:
            def transform_targets(self, y_raw):
                return y_raw
            def inverse_targets(self, y):
                return y

        class Full(OnlyTargets):
            def inverse_predictions(self, pred):
                return pred

        assert not isinstance(OnlyTargets(), TargetScaler)
        assert isinstance(Full(), TargetScaler)
