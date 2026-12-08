"""Portable morphology prior for ranking candidate division parents.

The model intentionally stays small: robust feature transforms followed by a
regularized logistic score. Training may use SciPy, while Kaggle inference only
requires NumPy and the exported JSON coefficients.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


FEATURE_NAMES = (
    "i_peak",
    "i_mean",
    "contrast",
    "fg_um3",
    "ext_major",
    "ext_minor",
    "elong",
    "aniso",
    "bimodal",
    "fg_frac",
    "d_peak_prev",
    "d_peak_next",
    "d_mean_prev",
    "d_mean_next",
    "r_fg_prev",
    "r_fg_next",
    "d_elong_prev",
    "d_elong_next",
)

LOG_FEATURES = frozenset({
    "fg_um3", "ext_major", "ext_minor", "elong", "aniso",
    "r_fg_prev", "r_fg_next",
})


def transform_value(name: str, value: object) -> float:
    """Convert a raw feature to the model's stable numeric representation."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    if not math.isfinite(out):
        return float("nan")
    if name in LOG_FEATURES:
        return math.log(max(out, 1e-6))
    return out


def rows_to_matrix(
    rows: Sequence[Mapping[str, object]],
    feature_names: Sequence[str] = FEATURE_NAMES,
) -> np.ndarray:
    return np.asarray([
        [transform_value(name, row.get(name)) for name in feature_names]
        for row in rows
    ], dtype=np.float64)


@dataclass(frozen=True)
class DivisionMorphologyModel:
    feature_names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    median: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: float
    version: int = 1

    def _standardize(self, matrix: np.ndarray) -> np.ndarray:
        x = np.asarray(matrix, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        if x.shape[1] != len(self.feature_names):
            raise ValueError(
                f"expected {len(self.feature_names)} features, got {x.shape[1]}"
            )
        x = np.where(np.isfinite(x), x, self.median)
        x = np.clip(x, self.lower, self.upper)
        return (x - self.median) / self.scale

    def predict_logit_matrix(self, matrix: np.ndarray) -> np.ndarray:
        return self._standardize(matrix) @ self.coefficients + self.intercept

    def predict_proba_matrix(self, matrix: np.ndarray) -> np.ndarray:
        logits = self.predict_logit_matrix(matrix)
        return np.exp(-np.logaddexp(0.0, -logits))

    def predict_proba(self, rows: Sequence[Mapping[str, object]]) -> np.ndarray:
        return self.predict_proba_matrix(rows_to_matrix(rows, self.feature_names))

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "feature_names": list(self.feature_names),
            "lower": self.lower.tolist(),
            "upper": self.upper.tolist(),
            "median": self.median.tolist(),
            "scale": self.scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "intercept": self.intercept,
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "DivisionMorphologyModel":
        names = tuple(str(v) for v in payload["feature_names"])

        def array(key: str) -> np.ndarray:
            values = np.asarray(payload[key], dtype=np.float64)
            if values.shape != (len(names),):
                raise ValueError(f"invalid {key} shape {values.shape}")
            return values

        model = cls(
            feature_names=names,
            lower=array("lower"),
            upper=array("upper"),
            median=array("median"),
            scale=array("scale"),
            coefficients=array("coefficients"),
            intercept=float(payload["intercept"]),
            version=int(payload.get("version", 1)),
        )
        if np.any(model.scale <= 0.0):
            raise ValueError("all feature scales must be positive")
        return model

    @classmethod
    def load(cls, path: str | Path) -> "DivisionMorphologyModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)


def fit_preprocessor(matrix: np.ndarray) -> tuple[np.ndarray, ...]:
    """Fit winsorization and robust scaling using training rows only."""
    x = np.asarray(matrix, dtype=np.float64)
    x = np.where(np.isfinite(x), x, np.nan)
    median = np.nanmedian(x, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    filled = np.where(np.isfinite(x), x, median)
    lower = np.quantile(filled, 0.01, axis=0)
    upper = np.quantile(filled, 0.99, axis=0)
    clipped = np.clip(filled, lower, upper)
    q25 = np.quantile(clipped, 0.25, axis=0)
    q75 = np.quantile(clipped, 0.75, axis=0)
    scale = q75 - q25
    fallback = np.std(clipped, axis=0)
    scale = np.where(scale > 1e-8, scale, fallback)
    scale = np.where(scale > 1e-8, scale, 1.0)
    median = np.median(clipped, axis=0)
    return lower, upper, median, scale
