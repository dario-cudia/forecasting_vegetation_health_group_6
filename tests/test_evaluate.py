"""Test del lettore delle aree e del formato del test nascosto (src/evaluate.py), owner C.

Il test nascosto ha lo stesso formato degli altri split: `.npz` + `.json` per area, con `target`
e `target_mask`; le aree sono celle di latitudine come `45.25` (protocol_decisions.md §6).
Qui si controllano solo formato e shape: le metriche vere restano a test_metrics.py.
"""
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.contracts import INDICES, ContractError
from src.evaluate import TARGET_COLUMNS, area_naive, evaluate_split, read_area, read_split, targets_table
from tests.area_files import write_area

OOD_S = Path(__file__).resolve().parents[1] / "DATA" / "ood-s_chopped_multi_output_clear_sky"


def flat(value, n=1):
    """Target (n, 3 passi, 3 indici) tutti uguali a `value`."""
    return np.full((n, 3, 3), value, dtype=np.float32)


def lasts(n=1, values=(0.5, 0.4, 0.3)):
    return np.tile(np.array(values, dtype=np.float32), (n, 1))


def cell(table, sample_id, query, index):
    row = table[(table["sample_id"] == sample_id) & (table["query"] == query) & (table["index"] == index)]
    assert len(row) == 1
    return row.iloc[0]


def test_reads_area_named_as_latitude_cell(tmp_path):
    area = read_area(write_area(tmp_path, "45.25", flat(0.6, n=2), lasts(2)))
    assert area.name == "45.25"
    assert area.target.shape == (2, 3, 3)
    assert area.target_mask.shape == (2, 3, 3)


def test_area_name_is_an_opaque_string(tmp_path):
    # Come float diventerebbe "45.5": il nome del file si usa così com'è.
    table = targets_table(read_area(write_area(tmp_path, "45.50", flat(0.6), lasts())), "hidden")
    assert set(table["sample_id"]) == {"hidden/45.50/0"}


def test_one_row_per_window_query_and_index(tmp_path):
    table = targets_table(read_area(write_area(tmp_path, "45.25", flat(0.6, n=2), lasts(2))), "hidden")
    assert list(table.columns) == list(TARGET_COLUMNS)
    assert len(table) == 2 * 3 * 3
    assert sorted(set(table["sample_id"])) == ["hidden/45.25/0", "hidden/45.25/1"]


def test_target_mask_makes_target_invalid(tmp_path):
    target = flat(0.6)
    mask = np.zeros((1, 3, 3), dtype=bool)
    mask[0, 1, 1] = True  # passo 1, GNDVI mancante
    target[0, 1, 1] = 9.9  # valore spazzatura sotto la maschera: non va mai letto
    table = targets_table(read_area(write_area(tmp_path, "45.25", target, lasts(), target_mask=mask)), "hidden")

    masked = cell(table, "hidden/45.25/0", 1, "GNDVI")
    assert not masked["y_valid"]
    assert math.isnan(masked["y_raw"])
    kept = cell(table, "hidden/45.25/0", 1, "NDVI")
    assert kept["y_valid"]
    assert kept["y_raw"] == pytest.approx(0.6)
    assert table["y_valid"].sum() == 8


def test_nan_target_without_mask_is_invalid(tmp_path):
    target = flat(0.6)
    target[0, 2, 0] = np.nan
    table = targets_table(read_area(write_area(tmp_path, "45.25", target, lasts())), "hidden")
    assert not cell(table, "hidden/45.25/0", 2, "NDVI")["y_valid"]


def test_target_dates_and_horizons(tmp_path):
    # area_files: storia dal 01/05/2021 al 21/05/2021, target alle posizioni future 9, 19, 29.
    table = targets_table(read_area(write_area(tmp_path, "45.25", flat(0.6), lasts())), "hidden")
    expected = {0: ("2021-05-31", 10), 1: ("2021-06-10", 20), 2: ("2021-06-20", 30)}
    for query, (day, horizon) in expected.items():
        row = cell(table, "hidden/45.25/0", query, "EVI")
        assert row["target_date"] == day
        assert row["horizon_days"] == horizon


def horizons_with_hidden_observations(tmp_path, hidden):
    """Anticipi dei tre passi quando mancano le osservazioni `hidden`: coppie (giorno, indice)."""
    area = read_area(write_area(tmp_path, "45.25", flat(0.6), lasts()))
    mask = area.history_mask.copy()
    mask[0] = mask[0].copy()
    for day, index in hidden:
        mask[0][day, area.feature_names.index(f"target_history_avg_{index}_clear_sky")] = True
    table = targets_table(replace(area, history_mask=mask), "hidden")
    return [cell(table, "hidden/45.25/0", q, "NDVI")["horizon_days"] for q in range(3)]


# area_files osserva gli indici nei giorni 0, 10 e 20 (l'ultimo della storia).
@pytest.mark.parametrize("hidden, expected", [
    ([(20, name) for name in INDICES], [20, 30, 40]),
    ([(20, "EVI")], [20, 30, 40]),  # conta l'ultimo giorno con tutti e tre gli indici
    ([(d, "EVI") for d in (0, 10, 20)] + [(20, "NDVI"), (20, "GNDVI")], [20, 30, 40]),  # EVI mai osservato
    ([(d, name) for d in (0, 10, 20) for name in INDICES], [10, 20, 30]),  # nessuna osservazione: fine storia
], ids=["ultimo-giorno-vuoto", "ultimo-giorno-parziale", "indice-mai-osservato", "storia-vuota"])
def test_horizon_counts_from_last_observation(tmp_path, hidden, expected):
    assert horizons_with_hidden_observations(tmp_path, hidden) == expected


def test_last_raw_is_last_observed_index_value(tmp_path):
    table = targets_table(read_area(write_area(tmp_path, "45.25", flat(0.6), lasts(values=(0.5, 0.4, 0.3)))), "hidden")
    for index, value in zip(INDICES, (0.5, 0.4, 0.3), strict=True):
        assert cell(table, "hidden/45.25/0", 0, index)["last_raw"] == pytest.approx(value)


def test_missing_required_key_is_rejected(tmp_path):
    npz = write_area(tmp_path, "45.25", flat(0.6), lasts(), drop_keys=("target_mask",))
    with pytest.raises(ContractError, match="target_mask"):
        read_area(npz)


def test_future_noise_is_not_required(tmp_path):
    # future_noise è un input vietato: il lettore non deve dipenderne.
    npz = write_area(tmp_path, "45.25", flat(0.6), lasts(), drop_keys=("future_noise",))
    assert read_area(npz).name == "45.25"


def test_target_names_in_other_order_are_rejected(tmp_path):
    names = ["avg_GNDVI_clear_sky", "avg_NDVI_clear_sky", "avg_EVI_clear_sky"]
    npz = write_area(tmp_path, "45.25", flat(0.6), lasts(), target_names=names)
    with pytest.raises(ContractError, match="target_names"):
        read_area(npz)


def test_missing_json_is_rejected(tmp_path):
    npz = write_area(tmp_path, "45.25", flat(0.6), lasts())
    npz.with_suffix(".json").unlink()
    with pytest.raises(ContractError, match="45.25.json"):
        read_area(npz)


def test_target_shape_is_checked(tmp_path):
    npz = write_area(tmp_path, "45.25", np.full((1, 2, 3), 0.6, dtype=np.float32), lasts())
    with pytest.raises(ContractError, match="target"):
        read_area(npz)


def test_read_split_reads_every_area_and_skips_scaler(tmp_path):
    write_area(tmp_path, "45.25", flat(0.6), lasts())
    write_area(tmp_path, "36.75", flat(0.6), lasts())
    (tmp_path / "scaler.json").write_text(json.dumps({"mean": [0.0]}), encoding="utf-8")
    assert [a.name for a in read_split(tmp_path)] == ["36.75", "45.25"]


def test_hidden_format_goes_through_official_metrics(tmp_path):
    # Area a cella di latitudine con target_mask parziale: il valutatore la legge senza errori
    # e conta solo i target non mascherati.
    mask = np.zeros((2, 3, 3), dtype=bool)
    mask[0, 1, 0] = True  # NDVI
    mask[1, 0, 2] = True  # EVI
    mask[1, 2, 2] = True  # EVI
    area = read_area(write_area(tmp_path, "45.25", flat(0.6, n=2), lasts(2), target_mask=mask))
    table = targets_table(area, "hidden")
    table = table.assign(run_id="dummy", q10=table["last_raw"] - 0.05, q50=table["last_raw"],
                         q90=table["last_raw"] + 0.05)

    res = evaluate_split(table, [area], "hidden")

    assert {name: res[name]["n_items"] for name in INDICES} == {"NDVI": 5, "GNDVI": 6, "EVI": 4}
    for name in INDICES:
        assert res[name]["n_windows"] == 2
        assert res[name]["mase"] == pytest.approx(1.0)  # q50 = persistenza


def test_predictions_missing_a_window_are_rejected(tmp_path):
    # Una finestra dello split senza predizioni non deve sparire in silenzio dalle metriche.
    area = read_area(write_area(tmp_path, "45.25", flat(0.6, n=2), lasts(2)))
    table = targets_table(area, "hidden")
    table = table.assign(run_id="dummy", q10=table["last_raw"] - 0.05, q50=table["last_raw"],
                         q90=table["last_raw"] + 0.05)
    table = table[table["sample_id"] != "hidden/45.25/1"]
    with pytest.raises(ContractError, match="hidden/45.25/1"):
        evaluate_split(table, [area], "hidden")


def test_area_naive_comes_from_raw_history(tmp_path):
    area = read_area(write_area(tmp_path, "45.25", flat(0.6, n=2), lasts(2, values=(0.5, 0.4, 0.3))))
    naive = area_naive(area, "hidden")
    assert list(naive.index) == ["hidden/45.25/0", "hidden/45.25/1"]
    np.testing.assert_allclose(naive.loc["hidden/45.25/1"].to_numpy(), [0.5, 0.4, 0.3], atol=1e-6)


@pytest.mark.skipif(not OOD_S.is_dir(), reason="DATA/ assente: prova sul formato di OOD-S saltata")
def test_real_ood_s_has_the_hidden_test_format():
    # Prova sul formato di OOD-S (aree a celle di latitudine) senza calcolare metriche.
    areas = read_split(OOD_S)
    assert areas
    for area in areas:
        n = area.target.shape[0]
        table = targets_table(area, "ood-s")
        assert len(table) == n * 9, area.name
        assert table["y_valid"].any(), area.name
        assert (table["horizon_days"] > 0).all(), area.name
