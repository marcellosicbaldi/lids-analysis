"""Cosine fitting utilities for LIDS rhythmicity analyses.

The functions in this module implement the projection-based cosine fit used in
the accompanying notebook, along with the LIDS fit quality metrics reported in
Roenneberg et al. (2018).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import pearsonr


DEFAULT_PERIODS = np.arange(30, 181, 5)


@dataclass(frozen=True)
class LIDSCosineFit:
    """Best cosine fit and summary metrics for one LIDS bout."""

    fitted_values: NDArray[np.float64]
    period: float
    amplitude: float
    phase: float
    offset: float
    pearson_r: float
    p_value: float
    mri: float


def _as_1d_float_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Convert input values to a finite-compatible one-dimensional float array."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    return array


def _paired_finite_values(
    x: ArrayLike,
    y: ArrayLike,
    *,
    x_name: str = "x",
    y_name: str = "y",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return paired finite observations from two equal-length arrays."""
    x_array = _as_1d_float_array(x, x_name)
    y_array = _as_1d_float_array(y, y_name)

    if x_array.shape != y_array.shape:
        raise ValueError(f"{x_name} and {y_name} must have the same length.")

    finite_mask = np.isfinite(x_array) & np.isfinite(y_array)
    return x_array[finite_mask], y_array[finite_mask]


def cosine_fit(
    data: ArrayLike,
    time_index: ArrayLike,
    period: float,
) -> tuple[NDArray[np.float64], float, float, float]:
    """Fit a static cosine curve to a time series.

    The fit follows the projection method used in the original analysis:

    ``y(t) = a * cos(2*pi*t/period) + b * sin(2*pi*t/period) + offset``

    Parameters
    ----------
    data:
        One-dimensional LIDS values.
    time_index:
        Time points corresponding to ``data``, expressed in minutes from bout
        onset.
    period:
        Candidate cosine period in minutes.

    Returns
    -------
    tuple
        ``(fitted_values, amplitude, phase, offset)``.
    """
    if period <= 0:
        raise ValueError("period must be positive.")

    values, times = _paired_finite_values(
        data,
        time_index,
        x_name="data",
        y_name="time_index",
    )
    if values.size == 0:
        raise ValueError("data and time_index must contain at least one finite pair.")

    angular_time = times * (2 * np.pi / period)
    cosine_component = np.cos(angular_time)
    sine_component = np.sin(angular_time)

    a = 2 * np.mean(values * cosine_component)
    b = 2 * np.mean(values * sine_component)
    amplitude = float(np.sqrt(a**2 + b**2))
    phase = float(np.arctan2(b, a))
    offset = float(np.mean(values))

    full_time_index = _as_1d_float_array(time_index, "time_index")
    full_angular_time = full_time_index * (2 * np.pi / period)
    fitted_values = (
        a * np.cos(full_angular_time)
        + b * np.sin(full_angular_time)
        + offset
    )

    return fitted_values, amplitude, phase, offset


def lids_pearson_r(lids: ArrayLike, fitted_cosine: ArrayLike) -> tuple[float, float]:
    """Return Pearson's r and p-value between LIDS data and the fitted cosine."""
    lids_values, fitted_values = _paired_finite_values(
        lids,
        fitted_cosine,
        x_name="lids",
        y_name="fitted_cosine",
    )
    if lids_values.size < 2:
        raise ValueError("At least two finite paired observations are required.")
    if (
        np.allclose(lids_values, lids_values[0])
        or np.allclose(fitted_values, fitted_values[0])
    ):
        return float("nan"), float("nan")

    result = pearsonr(lids_values, fitted_values)
    return float(result.statistic), float(result.pvalue)


def lids_mse(lids: ArrayLike, fitted_cosine: ArrayLike) -> float:
    """Return mean squared error between LIDS data and the fitted cosine."""
    lids_values, fitted_values = _paired_finite_values(
        lids,
        fitted_cosine,
        x_name="lids",
        y_name="fitted_cosine",
    )
    if lids_values.size == 0:
        raise ValueError("At least one finite paired observation is required.")

    return float(np.mean((lids_values - fitted_values) ** 2))


def lids_MSE(lids: ArrayLike, fitted_cosine: ArrayLike) -> float:
    """Backward-compatible alias for :func:`lids_mse`."""
    return lids_mse(lids, fitted_cosine)


def lids_mri(lids: ArrayLike, fitted_cosine: ArrayLike, amplitude: float) -> float:
    """Return the Munich Rhythmicity Index (MRI).

    MRI is defined as Pearson's ``r`` multiplied by the oscillation range
    ``2 * amplitude``.
    """
    pearson_r, _ = lids_pearson_r(lids, fitted_cosine)
    return float(pearson_r * (2 * amplitude))


def find_best_lids_fit(
    lids: ArrayLike,
    time_index: ArrayLike,
    periods: Iterable[float] = DEFAULT_PERIODS,
) -> LIDSCosineFit:
    """Select the cosine period that maximizes the LIDS MRI score."""
    best_fit: LIDSCosineFit | None = None

    for period in periods:
        fitted_values, amplitude, phase, offset = cosine_fit(lids, time_index, period)
        pearson_r, p_value = lids_pearson_r(lids, fitted_values)
        mri = pearson_r * (2 * amplitude)

        candidate = LIDSCosineFit(
            fitted_values=fitted_values,
            period=float(period),
            amplitude=amplitude,
            phase=phase,
            offset=offset,
            pearson_r=pearson_r,
            p_value=p_value,
            mri=float(mri),
        )

        candidate_score = np.nan_to_num(candidate.mri, nan=-np.inf)
        best_score = (
            -np.inf
            if best_fit is None
            else np.nan_to_num(best_fit.mri, nan=-np.inf)
        )

        if best_fit is None or candidate_score > best_score:
            best_fit = candidate

    if best_fit is None:
        raise ValueError("periods must contain at least one value.")

    return best_fit
