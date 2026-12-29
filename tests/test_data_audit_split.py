"""Test di schema, audit e split interno (src/data/schema.py, audit.py, split.py)."""
import json
from collections import Counter
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from src.config import load_config
from src.contracts import ContractError
from src.data.audit import build_manifest, sha256_text
from src.data.audit import main as audit_main
from src.data.schema import TRAIN_FOLDER, VEGETATION, flatten, read_tile_list, read_windows, window_errors
from src.data.split import SUBSETS, assign_tiles, build_splits, check_splits, load_splits, subset_ids, temporal_masks
from src.files import hash_split
from tests.area_files import write_area

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config().split
# Liste e conteggi di PIANO_AZIONE, protocollo punto 2.
PLAN_TILES = {
    "fit": "29SND 29SQB 29TQF 30TWK 30UYU 31TBF 31TCG 31TGN 32UMC 32UNC 34SEJ 34TDQ 34TET".split(),
    "val_spatial": "30UYV 31TCN 32UNG 33TYM 33UWT 33UXP 33VUE 34TCL 34TFP".split(),
    "calibration": "30TXS 30UXD 32TNR 33SXD 33TYN 33UVR 33VWE 34TCQ 34TDP".split(),
}
PLAN_COUNTS = {"fit": 30121, "val_temporal": 5519, "val_spatial": 12200, "calibration": 5426, "excluded": 2032}


def write_train(root, areas, n=4, start=date(2018, 5, 1)):
    folder = root / TRAIN_FOLDER
    for name in areas:
        write_area(folder, name, np.full((n, 3, 3), 0.5), np.full((n, 3), 0.4), start=start)
    return folder


@pytest.fixture
def area(tmp_path):
    return read_windows(write_area(tmp_path, "45.25", np.full((3, 3, 3), 0.5), np.full((3, 3), 0.4)))


class TestSchema:
    def test_days_of_each_window_in_order(self, area):
        w = flatten(area, rows=[2, 0])
        assert w.ids == ["train/45.25/2", "train/45.25/0"]
        assert w.start.tolist() == [0, 51, 102]
        assert w.first_day.astype(str).tolist() == ["2021-05-15", "2021-05-01"]
        assert w.query.tolist() == [[30, 40, 50]] * 2
        assert w.is_future.reshape(2, 51)[0].tolist() == [False] * 21 + [True] * 30
        assert not window_errors(w)

    def test_future_indices_are_erased_even_if_present(self, area):
        area.future[0][:, VEGETATION] = 0.9
        area.future_mask[0][:, VEGETATION] = False
        w = flatten(area)
        assert np.isnan(w.values[w.is_future][:, VEGETATION]).all()

    def test_future_noise_is_never_read(self, tmp_path):
        path = write_area(tmp_path, "a", np.full((1, 3, 3), 0.5), np.full((1, 3), 0.4), drop_keys=("future_noise",))
        assert not any("noise" in name for name in vars(read_windows(path)))

    @pytest.mark.parametrize("rule, breaks", [
        ("giorni non consecutivi", lambda a: a.future_timestamps[1].__setitem__(5, "2021-07-30T00:00:00")),
        ("diverse da 3", lambda a: a.history_mask[1].__setitem__((10, VEGETATION), True)),
        ("solo alcuni dei tre indici", lambda a: a.history_mask[1].__setitem__((10, 18), True)),
        ("fuori dal futuro o non crescenti", lambda a: a.target_positions.__setitem__((1, 2), 30)),
        ("fuori dal futuro o non crescenti", lambda a: a.target_positions.__setitem__((1, 2), 9)),
        ("date dei target diverse", lambda a: a.target_positions.__setitem__((1, 2), 28)),
        ("Fourier", lambda a: a.future_mask[1].__setitem__((3, 12), True)),
    ])
    def test_irregular_window_is_named(self, area, rule, breaks):
        breaks(area)
        found = {r: ids for r, ids in window_errors(flatten(area)).items() if rule in r}
        assert list(found.values()) == [["train/45.25/1"]]

    def test_wrong_columns_are_rejected(self, tmp_path):
        path = write_area(tmp_path, "a", np.full((1, 3, 3), 0.5), np.full((1, 3), 0.4))
        meta = json.loads(path.with_suffix(".json").read_text())
        meta["feature_names"][0], meta["feature_names"][1] = meta["feature_names"][1], meta["feature_names"][0]
        path.with_suffix(".json").write_text(json.dumps(meta))
        with pytest.raises(ContractError, match="21 colonne"):
            read_windows(path)


class TestAudit:
    def tile_list(self, tmp_path, names):
        path = tmp_path / "tiles.txt"
        path.write_text("# commento\n" + "\n".join(names) + "\n")
        return path

    def test_counts_before_and_after_the_filter(self, tmp_path):
        write_train(tmp_path, ["A", "B", "C"])
        m = build_manifest(tmp_path, self.tile_list(tmp_path, ["A", "C"]))
        assert (m["all_tiles"]["n_windows"], m["selected_tiles"]["n_windows"]) == (12, 8)
        assert [a for a, v in m["areas"].items() if v["selected"]] == ["A", "C"]
        assert m["errors"] == {}
        assert m["areas"]["A"]["windows_by_first_target_year"] == {"2018": 4}

    def test_missing_tile_fails(self, tmp_path):
        write_train(tmp_path, ["A"])
        with pytest.raises(ContractError, match="'Z'"):
            build_manifest(tmp_path, self.tile_list(tmp_path, ["A", "Z"]))

    def test_errors_are_written_and_block_the_split(self, tmp_path):
        folder = write_train(tmp_path, ["A"])
        meta = json.loads((folder / "A.json").read_text())
        meta["metadata_records"][2]["history_start"] = "2018-01-01T00:00:00"
        (folder / "A.json").write_text(json.dumps(meta))
        tiles, out = self.tile_list(tmp_path, ["A"]), tmp_path / "m.json"
        assert audit_main(["--data-root", str(tmp_path), "--tile-list", str(tiles), "--out", str(out)]) == 1
        m = json.loads(out.read_text(encoding="utf-8"))
        assert m["errors"]["metadata.history_start non corrisponde alle date"]["examples"] == ["train/A/2"]
        with pytest.raises(ContractError, match="manifest con errori"):
            build_splits(tmp_path, m, tiles, CFG)

    def test_text_hash_ignores_line_endings(self, tmp_path):
        (tmp_path / "a").write_bytes(b"x\ny\n")
        (tmp_path / "b").write_bytes(b"x\r\ny\r\n")
        assert sha256_text(tmp_path / "a") == sha256_text(tmp_path / "b")


class TestSplit:
    def test_big_tiles_go_to_fit_and_ties_follow_the_group_order(self):
        counts = {"big": 500, **{f"t{i}": 50 for i in range(10)}}
        groups = assign_tiles(counts, CFG)
        assert "big" in groups["fit"]
        assert sorted(sum(groups.values(), [])) == sorted(counts)
        assert {g: sum(counts[t] for t in ts) for g, ts in groups.items()} == \
            {"fit": 700, "val_spatial": 200, "calibration": 100}

    def test_window_on_the_cutoff_day(self):
        first = np.array(["2019-05-01", "2019-05-01", "2019-06-01", "2019-05-31"], dtype="datetime64[D]")
        last = np.array(["2019-05-31", "2019-06-01", "2019-07-01", "2019-07-01"], dtype="datetime64[D]")
        fit, temporal = temporal_masks(first, last, "2019-06-01")
        assert fit.tolist() == [True, False, False, False]
        assert temporal.tolist() == [False, False, True, False]

    def build(self, tmp_path):
        names = [f"T{i:02d}" for i in range(12)]
        write_train(tmp_path, names, n=10, start=date(2019, 4, 5))
        tiles = tmp_path / "tiles.txt"
        tiles.write_text("\n".join(names))
        manifest = build_manifest(tmp_path, tiles)
        return manifest, tiles, build_splits(tmp_path, manifest, tiles, replace(CFG, force_fit_min_share=0.5))

    def test_every_window_in_exactly_one_place(self, tmp_path):
        manifest, tiles, splits = self.build(tmp_path)
        assert sum(splits["counts"].values()) == 120
        assert all(splits["counts"].values())  # finestre prima, dopo e a cavallo del cutoff
        refit = subset_ids(splits, "refit")
        assert len(set(refit)) == 120 - splits["counts"]["calibration"]
        assert not set(refit) & set(subset_ids(splits, "calibration"))

    def test_changed_file_is_rejected(self, tmp_path):
        manifest, tiles, _ = self.build(tmp_path)
        write_area(tmp_path / TRAIN_FOLDER, "T03", np.full((10, 3, 3), 0.6), np.full((10, 3), 0.4))
        with pytest.raises(ContractError, match="T03"):
            build_splits(tmp_path, manifest, tiles, CFG)

    @pytest.mark.parametrize("corrupt, message", [
        (lambda s: s["sample_ids"]["calibration"].append(s["sample_ids"]["fit"][0]), "più subset"),
        (lambda s: s["tiles"]["calibration"].append(s["tiles"]["fit"][0]), "più gruppi"),
        (lambda s: s["sample_ids"]["calibration"].append(s["sample_ids"]["fit"].pop()), "altri tile"),
        (lambda s: s["sample_ids"]["val_temporal"].clear(), "vuoto"),
    ])
    def test_overlaps_are_rejected(self, tmp_path, corrupt, message):
        splits = self.build(tmp_path)[2]
        corrupt(splits)
        with pytest.raises(ContractError, match=message):
            check_splits(splits)


class TestFrozenSplit:
    """I file versionati in splits/, senza bisogno di DATA/."""

    splits = load_splits(ROOT / "splits" / "splits.json")
    manifest = json.loads((ROOT / "splits" / "manifest.json").read_text(encoding="utf-8"))

    def test_tiles_and_counts_of_the_plan(self):
        assert self.splits["tiles"] == PLAN_TILES
        assert self.splits["counts"] == PLAN_COUNTS
        assert {s: len(self.splits["sample_ids"][s]) for s in SUBSETS} == \
            {s: PLAN_COUNTS[s] for s in SUBSETS}
        assert len(subset_ids(self.splits, "refit")) == 49872

    def test_manifest_counts_of_the_plan(self):
        assert self.manifest["errors"] == {}
        assert self.manifest["all_tiles"]["n_windows"] == 104699
        assert self.manifest["selected_tiles"]["n_windows"] == 55298
        assert self.manifest["selected_tiles"]["windows_by_first_target_year"] == \
            {"2017": 4528, "2018": 26572, "2019": 23421, "2020": 777}

    def test_files_belong_together(self):
        assert self.splits["manifest_hash"] == hash_split(self.manifest)
        for path in (ROOT / "splits" / "train_tiles_crop60.txt", ROOT / "train_tiles_crop60.txt"):
            assert sha256_text(path) == self.manifest["tile_list_sha256"] == self.splits["tile_list_sha256"]
        assert Counter(sum(self.splits["tiles"].values(), [])) == \
            Counter(read_tile_list(ROOT / "train_tiles_crop60.txt"))
        assert {k: self.splits[k] for k in ("option", "seed", "temporal_cutoff")} == \
            {"option": CFG.option, "seed": CFG.seed, "temporal_cutoff": CFG.temporal_cutoff}
