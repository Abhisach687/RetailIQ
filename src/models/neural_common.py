"""Reusable preprocessing and setup helpers for PyTorch forecasting models.

The feature preparation here is suitable for tabular neural networks such as
the MLP in this project. The seed and device helpers can also be shared by
future sequence models such as an LSTM or TFT.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data import ID_FEATURES
from src.models.lightgbm_model import FEATURE_COLUMNS


NUMERIC_FEATURES = [
    name for name in FEATURE_COLUMNS if name not in ID_FEATURES and name != "dt"
]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch so runs can be repeated more closely."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # These settings avoid some sources of run-to-run variation on GPUs.
    # Small differences can still occur across hardware and PyTorch versions.
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def choose_device() -> Any:
    """Use an NVIDIA GPU when PyTorch can access one; otherwise use the CPU."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _robust_center_scale(values: np.ndarray) -> tuple[float, float]:
    """Return a median and interquartile range, with safe fallbacks."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0

    center = float(np.median(finite))
    lower, upper = np.percentile(finite, [25, 75])
    scale = float(upper - lower)
    if not np.isfinite(scale) or scale < 1e-8:
        scale = float(np.std(finite))
    if not np.isfinite(scale) or scale < 1e-8:
        scale = 1.0
    return center, scale


@dataclass
class TabularPreprocessor:
    """Store fold-fitted ID vocabularies and robust numeric scaling values.

    IDs become integer category codes for neural-network embeddings. Numeric
    features are median-imputed, centered, and scaled using only the training
    fold. Missing-value indicators preserve useful information about gaps.
    """

    categorical_columns: list[str]
    numeric_columns: list[str]
    category_values: dict[str, list[int]]
    numeric_medians: list[float]
    numeric_centers: list[float]
    numeric_scales: list[float]
    target_center: float
    target_scale: float
    clip_value: float = 15.0

    @classmethod
    def fit(
        cls,
        training_features: pd.DataFrame,
        training_target: pd.Series,
        available_ids: pd.DataFrame,
    ) -> "TabularPreprocessor":
        """Learn encodings and scaling from one fold's training data only."""
        category_values = {
            column: sorted(
                int(value) for value in available_ids[column].dropna().unique()
            )
            for column in ID_FEATURES
        }

        numeric = training_features[NUMERIC_FEATURES].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=np.float64)
        medians: list[float] = []
        centers: list[float] = []
        scales: list[float] = []
        for column in numeric.T:
            finite = column[np.isfinite(column)]
            median = float(np.median(finite)) if finite.size else 0.0
            filled = np.where(np.isfinite(column), column, median)
            center, scale = _robust_center_scale(filled)
            medians.append(median)
            centers.append(center)
            scales.append(scale)

        target_values = training_target.to_numpy(dtype=np.float64)
        target_center, target_scale = _robust_center_scale(target_values)
        return cls(
            categorical_columns=list(ID_FEATURES),
            numeric_columns=list(NUMERIC_FEATURES),
            category_values=category_values,
            numeric_medians=medians,
            numeric_centers=centers,
            numeric_scales=scales,
            target_center=target_center,
            target_scale=target_scale,
        )

    def transform(
        self,
        features: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert a feature table into category codes and scaled numbers."""
        category_codes = np.zeros(
            (len(features), len(self.categorical_columns)), dtype=np.int64
        )
        for column_index, column in enumerate(self.categorical_columns):
            # Code zero is reserved for an ID that was not known in training.
            lookup = {
                value: code
                for code, value in enumerate(self.category_values[column], start=1)
            }
            mapped = features[column].map(lookup).fillna(0)
            category_codes[:, column_index] = mapped.to_numpy(dtype=np.int64)

        raw_numeric = features[self.numeric_columns].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=np.float64)
        missing_flags = ~np.isfinite(raw_numeric)
        medians = np.asarray(self.numeric_medians, dtype=np.float64)
        centers = np.asarray(self.numeric_centers, dtype=np.float64)
        scales = np.asarray(self.numeric_scales, dtype=np.float64)
        filled = np.where(missing_flags, medians, raw_numeric)
        scaled = np.clip(
            (filled - centers) / scales,
            -self.clip_value,
            self.clip_value,
        )

        # Include one 0/1 column per numeric feature to show when it was absent.
        numeric_features = np.concatenate(
            [scaled, missing_flags.astype(np.float64)], axis=1
        ).astype(np.float32)
        return category_codes, numeric_features

    def scaled_target(self, target: pd.Series | np.ndarray) -> np.ndarray:
        """Robustly scale the continuous sales target for stable optimization."""
        values = np.asarray(target, dtype=np.float32)
        return ((values - self.target_center) / self.target_scale).astype(np.float32)

    def restore_target(self, scaled_target: np.ndarray) -> np.ndarray:
        """Convert model output back to the original normalized-sales scale."""
        return (
            np.asarray(scaled_target, dtype=np.float32) * self.target_scale
            + self.target_center
        )

    def embedding_dimensions(self, multiplier: float = 1.0) -> list[int]:
        """Choose a compact embedding width based on each ID's vocabulary size."""
        dimensions: list[int] = []
        for column in self.categorical_columns:
            count = max(1, len(self.category_values[column]))
            width = round(1.6 * np.sqrt(count) * multiplier)
            dimensions.append(max(4, min(64, int(width))))
        return dimensions

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-like preprocessing state to save beside model weights."""
        return {
            "categorical_columns": self.categorical_columns,
            "numeric_columns": self.numeric_columns,
            "category_values": self.category_values,
            "numeric_medians": self.numeric_medians,
            "numeric_centers": self.numeric_centers,
            "numeric_scales": self.numeric_scales,
            "target_center": self.target_center,
            "target_scale": self.target_scale,
            "clip_value": self.clip_value,
        }

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> "TabularPreprocessor":
        """Rebuild preprocessing state from a saved model checkpoint."""
        return cls(**saved)


