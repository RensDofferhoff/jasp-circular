"""Shared QML option coercion, period normalization, factor ordering, and D11 helpers."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import field_validator

import jasp

PeriodMode = Literal["pi", "pi2", "custom"]
AlphaChoice = Literal["0.001", "0.01", "0.05", "0.1"]

CONCENTRATION_TOLERANCE = 1e-3

CITATION_MODULE = "Aaron Bahde and Philipp Berens (2019). University of Tuebingen."
CITATION_CIRCULAR = (
    "Ulric Lund and Claudio Agostinelli (2017). Circular (Version 0.4-93): Circular Statistics [R Package]."
)
CITATION_RAO = (
    "Gerald Russell and Daniel Levitin (2007). An Extended Table of Probability Values for Raos Spacing Test."
)
CITATION_LOCKHART = (
    "R. A. Lockhart and M. A. Stephens (1985). Tests of Fit for the Von Mises Distribution."
)
CITATION_HARRISON = (
    "D. Harrison, G.K Kanji and R. J. Gadsden (2016). Analysis of Variance for Circular Data."
)


def coerce_alpha_str(val: Any, default: str = "0.01") -> str:
    """Normalize alpha radio values (`'0.01'`, `0.01`, `['0.05']`, `{value: ...}`)."""
    v = jasp.qml.unwrap_component_scalar(val)
    if v is None or v == "":
        return default
    f = float(v)
    for target in (0.001, 0.01, 0.05, 0.1):
        if math.isclose(f, target, rel_tol=1e-9, abs_tol=1e-12):
            return f"{target:g}"
    raise ValueError(f"Unsupported alpha level: {val!r}. Expected one of 0.001, 0.01, 0.05, 0.1.")


def resolve_period(period: str, custom_period: float) -> float:
    """Resolve QML `(period, customPeriod)` to a positive finite numeric period."""
    p = str(period or "pi2")
    if p == "pi":
        return math.pi
    if p == "pi2":
        return 2.0 * math.pi
    val = float(custom_period)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Period must be a finite positive number, got {custom_period!r}.")
    return val


def decode_label(data: jasp.Dataset, col: str) -> str:
    """Return user-facing decoded display label for a column token."""
    return data.display_name(col)


def ordered_factor_levels(series: pl.Series) -> list[str]:
    """Return categorical factor levels preserving metadata/first-seen order (consistent with `factor_strings`)."""
    if isinstance(series.dtype, pl.Enum):
        return jasp.factor_levels(series)
    if series.dtype.is_float():
        clean = series.drop_nulls().drop_nans().unique().sort().to_list()
        return [jasp.format_level_value(v) for v in clean]
    if series.dtype == pl.Boolean:
        clean = series.drop_nulls().unique().sort().to_list()
        return [jasp.format_level_value(v) for v in clean]
    return jasp.factor_levels(series)


def factor_strings(series: pl.Series) -> list[str | None]:
    """Convert a Polars factor/string/numeric series into nullable string labels via `jasp-sdk`."""
    return jasp.series_to_factor_labels(series)


def series_to_float64(series: pl.Series) -> np.ndarray:
    """Convert any Polars Series to float64 with nulls mapped to NaN via `jasp.series_to_numeric`."""
    return jasp.series_to_numeric(series).fill_null(float("nan")).to_numpy().astype(np.float64, copy=False)


def extract_float_array(series: pl.Series) -> tuple[np.ndarray, int, int, bool]:
    """Extract raw numeric column into finite/NaN float64 array.

    Returns `(valid_values, n_valid, n_missing, has_inf)`.
    """
    arr = series_to_float64(series)
    is_missing = np.isnan(arr)
    has_inf = bool(np.any(np.isinf(arr)))
    valid = arr[~is_missing]
    return valid, int(valid.size), int(is_missing.sum()), has_inf


def extract_group_series(
    sub: jasp.DatasetView,
    var_col: str,
    level_col: str | None = None,
    level_val: str | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int, bool]:
    """Extract a single variable (optionally filtered to one factor level) with aligned row IDs.

    Returns `(valid_values, valid_row_ids, n_valid, n_missing, has_inf)`.
    """
    df = sub.to_polars()
    raw_ids = sub.base_row_ids()
    base_ids = (
        np.arange(df.height, dtype=np.int64)
        if raw_ids is None
        else np.asarray(raw_ids, dtype=np.int64)
    )
    if level_col is not None and level_val is not None:
        labels = factor_strings(df[level_col])
        mask = np.array([lbl == level_val for lbl in labels], dtype=bool)
        col_series = df[var_col].filter(pl.Series(mask))
        row_ids = base_ids[mask]
    else:
        col_series = df[var_col]
        row_ids = base_ids

    arr = series_to_float64(col_series)
    is_missing = np.isnan(arr)
    has_inf = bool(np.any(np.isinf(arr)))
    valid_mask = ~is_missing
    return arr[valid_mask], row_ids[valid_mask], int(valid_mask.sum()), int(is_missing.sum()), has_inf


def check_concentration_error(
    rbar: float,
    var_label: str,
    level_label: str | None = None,
    *,
    tolerance: float = CONCENTRATION_TOLERANCE,
) -> str | None:
    """Classic JASP concentration guard matching `circtestsonesample.R` / `circtestsmultiplesample.R`."""
    if not math.isfinite(rbar) or abs(rbar - 1.0) < tolerance:
        if level_label is not None:
            return (
                f"The data of the variable {var_label} on level {level_label} exceeds the tolerance "
                "for the concentration. The data shows almost zero variance. "
                "Did you maybe specify the wrong period?"
            )
        return (
            f"The data of the variable {var_label} exceeds the tolerance for the concentration. "
            "The data shows almost zero variance. Did you maybe specify the wrong period?"
        )
    return None


def is_zero_variance(values: np.ndarray) -> bool:
    """Return True if fewer than 2 distinct finite values exist."""
    if values.size < 2:
        return True
    return bool(np.all(values == values[0]))


def format_period_footnote_text(period: str) -> list[dict[str, Any]]:
    """Build standard period note used across circular analyses."""
    return [
        {
            "id": "note_period",
            "text": "If not stated otherwise, all values are calculated on a normalized period of 2π.",
            "target": "table",
        }
    ]


def emit_error(report: jasp.Report, code: str, message: str, *, title: str = "Error") -> jasp.Report:
    """Record a structured diagnostic and user-visible error callout on `report`."""
    report.diagnose("error", code, message)
    report.callout(jasp.safe_slug_id("error", code), message, level="error", title=title)
    return report


class CircularBaseOptions(jasp.OptionsModel):
    """Shared Pydantic base config with QML wire unwrapping and period fields."""

    period: PeriodMode = "pi2"
    custom_period: jasp.QmlFloat = 360.0

    @field_validator("period", mode="before")
    @classmethod
    def _normalize_period(cls, v: Any) -> str:
        p = jasp.qml.coerce_single_str(v, "pi2")
        return p if p in ("pi", "pi2", "custom") else "pi2"
