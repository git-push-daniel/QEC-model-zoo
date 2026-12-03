"""Synthetic shots for Google Croissant datasets, sampled with Stim.

The generator reads which Google experiments a dataset uses from the shot table's
``stim_file`` column (same convention as the MWPM baseline), samples new shots from
each experiment's ``circuit_noisy.stim`` and returns them in the zoo's raw-sequence
format, i.e. the same format as ``CroissantDataLoader.get_train(raw=True)``:

    X[i] : float32 array (n_rows, n_raw_features), -1 where a round has no detector
    y[i] : logical flip label (0/1)

Raw layout: the detection events in Stim order, cut into rows of ``n_raw_features``.
Tested against the zoo raw data in ``tests/test_stim_shot_generator.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import stim

STIM_FILE_COLUMN = "stim_file"
NOISY_CIRCUIT_NAME = "circuit_noisy.stim"


class StimShotGenerator:
    """Sample fresh synthetic shots for every Google experiment used by a dataset."""

    def __init__(self, shot_df: pd.DataFrame, n_raw_features: int, seed: int = 0):
        """
        :param shot_df: Shot-level dataframe of the dataset (train split) with a ``stim_file`` column.
        :param n_raw_features: Number of raw detector columns per round (Croissant ``rawFeatures``).
        :param seed: Seed for the Stim samplers; successive ``sample`` calls return new shots.
        """
        if STIM_FILE_COLUMN not in shot_df.columns:
            raise ValueError(
                f"Dataset has no '{STIM_FILE_COLUMN}' column; synthetic shots are only "
                "supported for Google datasets that ship their Stim circuits."
            )
        self.n_raw_features = n_raw_features
        folder_of = {p: self._folder(p) for p in shot_df[STIM_FILE_COLUMN].dropna().unique()}
        folders = shot_df[STIM_FILE_COLUMN].map(folder_of)
        rows_per_folder = (
            shot_df.groupby(folders)["num_rounds"].unique().to_dict()
            if "num_rounds" in shot_df.columns else {}
        )
        self.circuit_paths = sorted({f / NOISY_CIRCUIT_NAME for f in folder_of.values()})
        self._samplers = []
        self._n_rows = []
        for i, path in enumerate(self.circuit_paths):
            circuit = stim.Circuit.from_file(path)
            self._n_rows.append(self._resolve_rows(path, circuit.num_detectors, rows_per_folder.get(path.parent)))
            self._samplers.append(circuit.compile_detector_sampler(seed=seed + i))

    # constructors

    @classmethod
    def from_dataloader(cls, dataloader, seed: int = 0) -> "StimShotGenerator":
        """Build from an already loaded ``CroissantDataLoader`` (train split only, no test information)."""
        return cls(
            shot_df=dataloader.get_train_df(),
            n_raw_features=len(dataloader.get_feature_columns(raw=True)),
            seed=seed,
        )

    # sampling

    def sample(self, shots_per_circuit: int) -> Tuple[List[np.ndarray], np.ndarray]:
        """Return ``shots_per_circuit`` new shots per experiment as (X, y), raw-sequence format."""
        X: List[np.ndarray] = []
        y: List[np.ndarray] = []
        for sampler, n_rows in zip(self._samplers, self._n_rows):
            dets, obs = sampler.sample(shots_per_circuit, separate_observables=True)
            X.extend(self.to_raw_rows(dets.astype(np.int8), self.n_raw_features, n_rows).astype(np.float32))
            y.append(obs[:, 0].astype(np.int8))
        return X, np.concatenate(y)

    @staticmethod
    def to_raw_rows(dets: np.ndarray, n_raw_features: int, n_rows: int | None = None) -> np.ndarray:
        """(shots, n_detectors) -> (shots, n_rows, n_raw_features) int8 in the zoo raw layout.

        ``n_rows`` selects the layout: ``n_detectors / n_raw_features`` rows means "full",
        otherwise (default) the "half edges" layout is used.
        """
        shots, n_dets = dets.shape
        if n_rows is not None and n_rows * n_raw_features == n_dets:
            return dets.reshape(shots, n_rows, n_raw_features).astype(np.int8)
        half = n_raw_features // 2
        n_rows = StimShotGenerator._half_edge_rows(n_dets, n_raw_features)
        out = np.full((shots, n_rows, n_raw_features), -1, dtype=np.int8)
        out[:, 0, :half] = dets[:, :half]
        out[:, 1:-1, :] = dets[:, half:n_dets - half].reshape(shots, n_rows - 2, n_raw_features)
        out[:, -1, :half] = dets[:, n_dets - half:]
        return out

    # helpers

    @staticmethod
    def _folder(stim_file: str) -> Path:
        """Experiment folder of a ``stim_file`` entry (Windows paths normalised, as in MWPM)."""
        return Path(str(stim_file).replace("\\", "/")).parent

    @staticmethod
    def _half_edge_rows(n_dets: int, n_raw_features: int) -> int:
        return (n_dets - 2 * (n_raw_features // 2)) // n_raw_features + 2

    def _resolve_rows(self, path: Path, n_dets: int, dataset_rows: np.ndarray | None) -> int:
        """Pick the layout whose row count matches the dataset; fail early if none does."""
        n = self.n_raw_features
        candidates = []
        if (n_dets - 2 * (n // 2)) % n == 0:
            candidates.append(self._half_edge_rows(n_dets, n))       # surface codes
        if n_dets % n == 0:
            candidates.append(n_dets // n)                            # repetition code
        if not candidates:
            raise ValueError(f"{path}: {n_dets} detectors do not fit {n} features per round.")
        if dataset_rows is None:
            return candidates[0]
        wanted = set(np.asarray(dataset_rows, dtype=int))
        for n_rows in candidates:
            if wanted == {n_rows}:
                return n_rows
        raise ValueError(
            f"{path}: circuit gives sequences of {candidates} rows, but the dataset uses "
            f"{sorted(wanted)} for this experiment (e.g. truncated shots)."
        )
