"""Tests for data.stim_shot_generator (synthetic shots in the zoo raw-sequence format).

Fast tests check the layout logic and need no data. The data tests compare against the
Google datasets and are skipped when those (or Google's original experiment folders) are
not downloaded:

1. Google's original alarms (``detection_events.b8``), converted with ``to_raw_rows``, must
   equal the zoo's ``raw.parquet`` cell by cell (first 5 training shots of every experiment).
2. Every training label must equal Google's ground truth (``obs_flips_actual.01``).
3. Simulated shots must have the dataset's row lengths, number of columns and -1 padding.

Run from the repository root:
    python -m unittest QEC_model_zoo/tests/test_stim_shot_generator.py -v
"""

import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import stim

_repo_code = Path(__file__).resolve().parent.parent
if str(_repo_code) not in sys.path:
    sys.path.insert(0, str(_repo_code))

from data.stim_shot_generator import NOISY_CIRCUIT_NAME, STIM_FILE_COLUMN, StimShotGenerator

_REPO_ROOT = _repo_code.parent
_GOOGLE_DATASETS = {
    "google_surface_d3": "02_google_surface_d3.json",
    "google_surface_d5": "03_google_surface_d5.json",
    "google_repetition_d25": "04_google_repetition_d25.json",
}
_SHOTS_PER_EXPERIMENT = 5
_SIM_SHOTS_PER_CIRCUIT = 100


class TestRawLayout(unittest.TestCase):

    def test_half_edge_layout_places_alarms_and_padding(self):
        dets = np.arange(40, dtype=np.int8).reshape(1, 40)          # d3, 5 rounds: 40 alarms
        rows = StimShotGenerator.to_raw_rows(dets, 8)[0]
        self.assertEqual(rows.shape, (6, 8))
        np.testing.assert_array_equal(rows[0], [0, 1, 2, 3, -1, -1, -1, -1])
        np.testing.assert_array_equal(rows[1], np.arange(4, 12))
        np.testing.assert_array_equal(rows[4], np.arange(28, 36))
        np.testing.assert_array_equal(rows[5], [36, 37, 38, 39, -1, -1, -1, -1])

    def test_full_layout_is_plain_reshape(self):
        dets = np.arange(48, dtype=np.int8).reshape(1, 48)
        rows = StimShotGenerator.to_raw_rows(dets, 24, n_rows=2)[0]
        np.testing.assert_array_equal(rows, np.arange(48).reshape(2, 24))

    def test_resolve_rows_picks_layout_matching_dataset(self):
        generator = StimShotGenerator.__new__(StimShotGenerator)
        generator.n_raw_features = 8
        self.assertEqual(generator._resolve_rows(Path("d3"), 40, np.array([6])), 6)   # half edges
        self.assertEqual(generator._resolve_rows(Path("d3"), 40, np.array([5])), 5)   # full rows
        generator.n_raw_features = 24
        self.assertEqual(generator._resolve_rows(Path("d25"), 1224, np.array([51])), 51)

    def test_resolve_rows_rejects_mismatching_dataset(self):
        generator = StimShotGenerator.__new__(StimShotGenerator)
        generator.n_raw_features = 8
        with self.assertRaises(ValueError):
            generator._resolve_rows(Path("d3"), 40, np.array([7]))
        with self.assertRaises(ValueError):
            generator._resolve_rows(Path("d3"), 41, None)

    def test_dataset_without_stim_files_is_rejected(self):
        with self.assertRaises(ValueError):
            StimShotGenerator(pd.DataFrame({"num_rounds": [2]}), 8)


class TestAgainstGoogleData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._cwd = os.getcwd()
        os.chdir(_REPO_ROOT)  # dataset and stim_file paths are relative to the repository root
        cls._cache = {}

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls._cwd)

    def _dataset(self, name: str) -> dict:
        """Load (once) the training shots, raw rows of the checked shots and paths for one dataset."""
        if name in self._cache:
            return self._cache[name]
        croissant = Path("datasets/croissant") / _GOOGLE_DATASETS[name]
        if not croissant.exists():
            self.skipTest(f"{croissant} not found")
        with open(croissant, "r") as f:
            meta = json.load(f)
        paths = {
            Path(d["contentUrl"].replace("\\", "/")).stem: Path(d["contentUrl"].replace("\\", "/"))
            for d in meta["distribution"] if d["contentUrl"].lower().endswith(".parquet")
        }
        if not (paths.get("train") and paths["train"].exists() and paths.get("raw") and paths["raw"].exists()):
            self.skipTest(f"{name}: train/raw parquet not downloaded")

        shot_col, rounds_col, target_col = meta["shotColumn"], meta["nRoundsColumn"], meta["targetColumn"]
        raw_cols, round_col = list(meta["rawFeatures"]), meta["rawRoundColumn"]
        index_col = "source_shot_id" if "source_shot_id" in pq.read_schema(paths["train"]).names else shot_col
        train = pd.read_parquet(paths["train"], columns=sorted({shot_col, index_col, STIM_FILE_COLUMN, rounds_col, target_col}))
        folder_of = {p: StimShotGenerator._folder(p) for p in train[STIM_FILE_COLUMN].unique()}
        train["folder"] = train[STIM_FILE_COLUMN].map(folder_of)
        if not all((f / NOISY_CIRCUIT_NAME).exists() and (f / "detection_events.b8").exists() for f in folder_of.values()):
            self.skipTest(f"{name}: Google's original experiment folders not found")

        picks = train.groupby("folder", sort=True).head(_SHOTS_PER_EXPERIMENT)
        raw = ds.dataset(paths["raw"]).to_table(
            columns=[shot_col, round_col] + raw_cols, filter=ds.field(shot_col).isin(picks[shot_col].tolist())
        ).to_pandas().sort_values([shot_col, round_col])
        data = dict(
            train=train, picks=picks, raw_rows={sid: g[raw_cols].to_numpy() for sid, g in raw.groupby(shot_col)},
            n_raw=len(raw_cols), shot_col=shot_col, index_col=index_col, rounds_col=rounds_col, target_col=target_col,
        )
        self._cache[name] = data
        return data

    @staticmethod
    def _google_alarms(folder: Path) -> np.ndarray:
        n_dets = stim.Circuit.from_file(folder / NOISY_CIRCUIT_NAME).num_detectors
        return stim.read_shot_data_file(path=str(folder / "detection_events.b8"), format="b8", num_detectors=n_dets)

    def test_google_alarms_converted_equal_zoo_raw(self):
        for name in _GOOGLE_DATASETS:
            with self.subTest(dataset=name):
                d = self._dataset(name)
                mismatches = 0
                for folder, shots in d["picks"].groupby("folder"):
                    alarms = self._google_alarms(folder)
                    for _, shot in shots.iterrows():
                        real = d["raw_rows"][shot[d["shot_col"]]]
                        converted = StimShotGenerator.to_raw_rows(
                            alarms[[shot[d["index_col"]]]].astype(np.int8), d["n_raw"], len(real))[0]
                        mismatches += int(not np.array_equal(converted, real))
                self.assertEqual(mismatches, 0, f"{mismatches} of {len(d['picks'])} shots differ from raw.parquet")

    def test_labels_equal_google_ground_truth(self):
        for name in _GOOGLE_DATASETS:
            with self.subTest(dataset=name):
                d = self._dataset(name)
                mismatches = 0
                for folder, shots in d["train"].groupby("folder"):
                    actual = np.array((folder / "obs_flips_actual.01").read_text().split(), dtype=int)
                    mismatches += int(np.sum(actual[shots[d["index_col"]].to_numpy()] != shots[d["target_col"]].to_numpy()))
                self.assertEqual(mismatches, 0, f"{mismatches} of {len(d['train'])} labels differ")

    def test_simulated_shots_match_raw_format(self):
        for name in _GOOGLE_DATASETS:
            with self.subTest(dataset=name):
                d = self._dataset(name)
                generator = StimShotGenerator(d["train"].rename(columns={d["rounds_col"]: "num_rounds"}), d["n_raw"])
                X, y = generator.sample(_SIM_SHOTS_PER_CIRCUIT)
                real_masks = {len(r): r < 0 for r in d["raw_rows"].values()}
                self.assertEqual({len(x) for x in X}, set(d["train"][d["rounds_col"]].astype(int)))
                self.assertTrue(all(x.shape[1] == d["n_raw"] for x in X))
                self.assertEqual(sum(not np.array_equal(x < 0, real_masks[len(x)]) for x in X), 0)
                self.assertTrue(set(np.unique(y)) <= {0, 1})


if __name__ == "__main__":
    unittest.main()
