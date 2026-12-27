"""Test del confronto fra run (src/report.py), owner C: tabella di ablation di Esperimenti §2.4 e §8.

I manifest sono scritti dai test, con numeri scelti a mano: nessuno viene da run vere.
"""
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from src.contracts import ContractError
from src.report import CORE_EXPERIMENTS, compare_runs, load_runs, main, render_comparison

FAKE_RUN = Path(__file__).parent / "fixtures" / "fake_run"
SEEDS = (42, 43, 44)


def manifest(experiment, seed=42, spatial=0.02, temporal=0.03, **changes):
    return {
        "experiment_id": experiment, "reference_id": CORE_EXPERIMENTS.get(experiment),
        "run_id": f"{experiment}_seed{seed}", "seed": seed, "status": "completed", "phase": "tuning",
        "data_hash": "d", "split_hash": "s", "metric_version": "m", "model_params": 1000, "wall_time_s": 60.0,
        "val_spatial_pinball": spatial, "val_temporal_pinball": temporal, "notes": "", "synthetic": False,
        **changes,
    }


def seeds_of(experiment, spatial, temporal=(0.03, 0.03, 0.03), **changes):
    return [manifest(experiment, s, a, b, **changes) for s, a, b in zip(SEEDS, spatial, temporal, strict=True)]


REFERENCE = seeds_of("E4b", (0.020, 0.022, 0.024))


def e5(spatial, temporal=(0.03, 0.03, 0.03)):
    """Riga di E5 confrontato con il suo riferimento E4b."""
    return compare_runs(REFERENCE + seeds_of("E5", spatial, temporal)).loc["E5"]


def save(root, *manifests):
    for m in manifests:
        folder = root / m["run_id"]
        folder.mkdir(parents=True)
        (folder / "run_manifest.json").write_text(json.dumps(m), encoding="utf-8")
    return root


# --- statistiche --------------------------------------------------------------------------------

def test_mean_and_sample_std_over_seeds():
    row = compare_runs(REFERENCE).loc["E4b"]
    assert row["seeds"] == "42 43 44"
    assert row["val_spatial_mean"] == pytest.approx(0.022)
    assert row["val_spatial_std"] == pytest.approx(0.002)  # ddof=1; con ddof=0 sarebbe 0.00163
    assert row["val_temporal_mean"] == pytest.approx(0.03)
    assert (row["model_params"], row["wall_time_s"]) == (1000, 60.0)


def test_std_of_a_single_run_is_not_available():
    assert math.isnan(compare_runs([manifest("E4b")]).loc["E4b", "val_spatial_std"])


def test_paired_difference_and_relative_delta():
    # d = 0.001, 0.001, 0.002; Δ = media(d) / media(ref) = 0.004 / 0.066
    row = e5((0.019, 0.021, 0.022), temporal=(0.0303, 0.0303, 0.0303))
    assert row["paired_seeds"] == 3
    assert row["diff_spatial_mean"] == pytest.approx(0.004 / 3)
    assert row["diff_spatial_std"] == pytest.approx(0.000577350, abs=1e-8)
    assert row["delta_spatial"] == pytest.approx(0.004 / 0.066)
    assert row["delta_temporal"] == pytest.approx(-0.01)
    assert row["seeds_improved"] == 3


def test_only_common_seeds_are_paired():
    # E5 ha solo i seed 43 e 44: il riferimento del Δ è la media di E4b su quei due seed.
    row = compare_runs(REFERENCE + seeds_of("E5", (0.0, 0.021, 0.022))[1:]).loc["E5"]
    assert row["paired_seeds"] == 2
    assert row["delta_spatial"] == pytest.approx(0.003 / 0.046)


def test_deterministic_baseline_is_compared_with_every_seed():
    # E0a ha una sola run, senza seed appaiabile.
    runs = [manifest("E0a", seed=None, spatial=0.03), *seeds_of("E1", (0.027, 0.028, 0.029))]
    row = compare_runs(runs).loc["E1"]
    assert row["paired_seeds"] == 3
    assert row["delta_spatial"] == pytest.approx(0.002 / 0.03)


# --- decisione ----------------------------------------------------------------------------------

def test_stable_gain_is_kept():
    row = e5((0.019, 0.021, 0.022))
    assert row["decision"] == "keep"
    assert "3/3" in row["reason"]


def test_gain_below_one_percent_is_dropped():
    assert e5((0.0199, 0.0219, 0.0239))["decision"] == "drop"  # Δ = 0.45%


def test_temporal_loss_above_one_percent_is_dropped():
    assert e5((0.019, 0.021, 0.022), temporal=(0.031, 0.031, 0.031))["decision"] == "drop"  # -3.3%


def test_gain_on_one_seed_only_is_inconclusive():
    assert e5((0.0201, 0.0221, 0.020))["decision"] == "inconclusive"  # Δ = 5.8%, ma 1/3


def test_gain_on_two_seeds_of_three_is_kept():
    assert e5((0.0201, 0.021, 0.022))["decision"] == "keep"


def test_fewer_than_three_paired_seeds_is_inconclusive():
    row = compare_runs(REFERENCE + seeds_of("E5", (0.01, 0.01, 0.01))[:2]).loc["E5"]
    assert row["decision"] == "inconclusive"
    assert "seed" in row["reason"]


def test_missing_reference_is_inconclusive():
    row = compare_runs(seeds_of("E5", (0.01, 0.01, 0.01))).loc["E5"]
    assert row["decision"] == "inconclusive"
    assert "E4b" in row["reason"]


def test_deterministic_pair_needs_one_run():
    runs = [manifest("E0a", seed=None, spatial=0.03), manifest("E0b", spatial=0.02)]
    assert compare_runs(runs).loc["E0b", "decision"] == "keep"


def test_unmeasured_pinball_is_not_a_zero():
    row = compare_runs(REFERENCE + seeds_of("E5", (0.01, 0.01, None))).loc["E5"]
    assert math.isnan(row["val_spatial_mean"])
    assert row["decision"] == "inconclusive"


# --- quali run entrano --------------------------------------------------------------------------

def test_experiments_without_runs_are_listed_as_not_run():
    table = compare_runs([])
    assert list(table.index) == ["E0a", "E0b", "E1", "E2", "E2F", "E3", "E4a", "E4b", "E5", "E6"]
    assert set(table["decision"]) == {"not_run"}
    assert table["val_spatial_mean"].isna().all()


def test_failed_runs_are_reported_but_not_averaged():
    failed = manifest("E4b", 45, spatial=None, status="failed", notes="loss non finita")
    row = compare_runs([*REFERENCE, failed]).loc["E4b"]
    assert row["seeds"] == "42 43 44"
    assert row["val_spatial_mean"] == pytest.approx(0.022)
    assert "E4b_seed45" in row["not_completed"] and "loss non finita" in row["not_completed"]


def test_optional_variants_follow_the_core_experiments():
    table = compare_runs(REFERENCE + seeds_of("E5c", (0.019, 0.021, 0.022), reference_id="E4b"))
    assert table.index[-1] == "E5c"
    assert table.loc["E5c", "reference_id"] == "E4b"
    assert table.loc["E5c", "delta_spatial"] == pytest.approx(0.004 / 0.066)


def test_final_ensemble_and_cqr_stay_out_of_the_ablation():
    table = compare_runs([*REFERENCE, manifest("E10a", reference_id="E6"), manifest("E10b", reference_id="E10a")])
    assert not {"E10a", "E10b"} & set(table.index)


# --- run non confrontabili ----------------------------------------------------------------------

def test_refit_runs_stay_out_of_the_ablation():
    # Il refit ha già visto i tile di validazione: né lo stesso seed né seed nuovi entrano nelle medie.
    refit = [manifest("E4b", s, 0.001, run_id=f"E4b_refit_seed{s}", phase="refit") for s in (42, 45)]
    pd.testing.assert_frame_equal(compare_runs(REFERENCE + refit), compare_runs(REFERENCE))


def test_unknown_phase_is_rejected():
    with pytest.raises(ContractError, match="phase"):
        compare_runs([manifest("E4b", phase="finale")])


def test_command_says_how_many_refit_runs_are_excluded(tmp_path, capsys):
    save(tmp_path, *REFERENCE, manifest("E4b", 45, run_id="E4b_refit_seed45", phase="refit"))
    assert main(["--runs", str(tmp_path)]) == 0
    assert "E4b_refit_seed45" in capsys.readouterr().out


def test_mixing_synthetic_and_real_runs_is_rejected():
    with pytest.raises(ContractError, match="sintetic"):
        compare_runs([*REFERENCE, manifest("E5", synthetic=True)])


@pytest.mark.parametrize("field", ["data_hash", "split_hash", "metric_version"])
@pytest.mark.parametrize("value", ["altro", None])
def test_runs_on_different_data_split_or_metrics_are_rejected(field, value):
    with pytest.raises(ContractError, match=field):
        compare_runs([*REFERENCE, manifest("E5", **{field: value})])


def test_two_completed_runs_with_the_same_seed_are_rejected():
    # Scegliere quale tenere guardando il risultato sarebbe cherry-picking: decide il gruppo.
    with pytest.raises(ContractError, match="E4b_bis"):
        compare_runs([*REFERENCE, manifest("E4b", 42, run_id="E4b_bis")])


def test_deterministic_baseline_with_two_seeds_is_rejected():
    with pytest.raises(ContractError, match="E0b"):
        compare_runs([manifest("E0b", 42), manifest("E0b", 43)])


def test_repeated_run_id_is_rejected():
    with pytest.raises(ContractError, match="run_id"):
        compare_runs([manifest("E4b", 42, run_id="x"), manifest("E4b", 43, run_id="x")])


def test_seeds_with_different_model_size_are_rejected():
    with pytest.raises(ContractError, match="model_params"):
        compare_runs([manifest("E4b", 42), manifest("E4b", 43, model_params=2000)])


def test_reference_other_than_the_protocol_is_rejected():
    with pytest.raises(ContractError, match="reference_id"):
        compare_runs([manifest("E6", reference_id="E4b")])


def test_unknown_status_is_rejected():
    with pytest.raises(ContractError, match="success"):
        compare_runs([manifest("E4b", status="success")])


# --- lettura e comando --------------------------------------------------------------------------

def test_load_runs_finds_every_manifest(tmp_path):
    save(tmp_path, *REFERENCE)
    (tmp_path / "snapshots" / "real_v0").mkdir(parents=True)  # cartella che non è una run
    assert [r["run_id"] for r in load_runs(tmp_path)] == ["E4b_seed42", "E4b_seed43", "E4b_seed44"]


def test_manifest_without_required_fields_is_rejected(tmp_path):
    broken = manifest("E4b")
    del broken["synthetic"]
    with pytest.raises(ContractError, match="synthetic"):
        load_runs(save(tmp_path, broken))


def test_truncated_manifest_names_the_file(tmp_path):
    save(tmp_path, manifest("E4b"))
    (tmp_path / "E4b_seed42" / "run_manifest.json").write_text('{"run_id": ', encoding="utf-8")
    with pytest.raises(ContractError, match="run_manifest.json"):
        load_runs(tmp_path)


def test_command_writes_the_csv(tmp_path, capsys):
    save(tmp_path / "runs", *REFERENCE, *seeds_of("E5", (0.019, 0.021, 0.022)))
    out = tmp_path / "results" / "experiments.csv"
    assert main(["--runs", str(tmp_path / "runs"), "--out", str(out)]) == 0
    assert "E5" in capsys.readouterr().out
    assert b"\r\n" not in out.read_bytes()
    table = pd.read_csv(out, index_col="experiment_id")
    assert table.loc["E5", "delta_spatial"] == pytest.approx(0.004 / 0.066)
    assert table.loc["E6", "decision"] == "not_run"
    assert ",NA," in out.read_text(encoding="utf-8")  # valori non misurati = NA, mai 0


def test_synthetic_runs_are_shown_but_never_written(tmp_path, capsys):
    assert main(["--runs", str(FAKE_RUN.parent)]) == 0
    assert "SINTETIC" in capsys.readouterr().out
    out = tmp_path / "experiments.csv"
    assert main(["--runs", str(FAKE_RUN.parent), "--out", str(out)]) == 2
    assert "sintetic" in capsys.readouterr().err
    assert not out.exists()


def test_missing_runs_folder_is_an_error(tmp_path, capsys):
    assert main(["--runs", str(tmp_path / "nope")]) == 2
    assert "nope" in capsys.readouterr().err


def test_render_shows_failed_runs():
    failed = manifest("E4b", 45, spatial=None, status="failed", notes="memoria esaurita")
    assert "memoria esaurita" in render_comparison(compare_runs([*REFERENCE, failed]))


@pytest.mark.parametrize("args", [[], ["run", "--runs", "runs"], ["run", "--out", "x.csv"]])
def test_ambiguous_arguments_are_rejected(args):
    with pytest.raises(SystemExit):
        main(args)


def test_output_is_printable_on_a_windows_console():
    runs = REFERENCE + seeds_of("E5", (0.019, 0.021, 0.022))
    render_comparison(compare_runs(runs)).encode("cp1252")
