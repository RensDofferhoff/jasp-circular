"""Shared QML option coercion, period normalization, factor ordering, and D11 helpers."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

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


def unwrap_qml(val: Any) -> Any:
    """Unwrap Qt/QML wire envelopes (`{value, types}`, `{value, optionKey}`, `{$jaspFloat}`)."""
    while isinstance(val, dict):
        if "$jaspFloat" in val:
            raw = str(val["$jaspFloat"]).strip().lower()
            if raw in ("inf", "+inf", "infinity", "+infinity"):
                return float("inf")
            if raw in ("-inf", "-infinity"):
                return float("-inf")
            if raw == "nan":
                return float("nan")
            return float(raw)
        if "value" in val and ("types" in val or "optionKey" in val or len(val) == 1):
            val = val["value"]
            continue
        break
    return val


def coerce_str_list(val: Any) -> list[str]:
    v = unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, (list, tuple)):
        out: list[str] = []
        for item in v:
            u = unwrap_qml(item)
            if isinstance(u, str) and u:
                out.append(u)
            elif u is not None and not isinstance(u, (dict, list, tuple)):
                s = str(u)
                if s:
                    out.append(s)
        return out
    return []


def coerce_single_str(val: Any) -> str:
    v = unwrap_qml(val)
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return coerce_single_str(v[0]) if v else ""
    return str(v)


def coerce_bool(val: Any, default: bool = False) -> bool:
    v = unwrap_qml(val)
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes", "on")
    return default


def coerce_float(val: Any, default: float) -> float:
    v = unwrap_qml(val)
    if v is None or v == "":
        return default
    if isinstance(v, (list, tuple)):
        return coerce_float(v[0], default) if v else default
    return float(v)


def coerce_alpha_str(val: Any, default: str = "0.01") -> str:
    """Normalize alpha radio values (`'0.01'`, `0.01`, `['0.05']`, `{value: ...}`)."""
    v = unwrap_qml(val)
    if v is None or v == "":
        return default
    if isinstance(v, (list, tuple)):
        return coerce_alpha_str(v[0], default) if v else default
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


def safe_slug(prefix: str, *parts: str) -> str:
    """Create a D11-token-safe structural node/footnote ID."""
    return jasp.slug_node_id("_".join(p for p in (prefix, *parts) if p))


def decode_label(data: jasp.Dataset, col: str) -> str:
    """Return user-facing decoded display label for a column token."""
    return data.display_name(col)


def ordered_factor_levels(series: pl.Series) -> list[str]:
    """Return categorical factor levels preserving metadata/first-seen order (never sorted)."""
    return jasp.factor_levels(series)


def factor_strings(series: pl.Series) -> list[str | None]:
    """Convert a Polars factor/string/numeric series into nullable string labels."""
    out: list[str | None] = []
    for v in series.to_list():
        if v is None:
            out.append(None)
        elif isinstance(v, float) and math.isnan(v):
            out.append(None)
        else:
            out.append(str(v))
    return out


def extract_float_array(series: pl.Series) -> tuple[np.ndarray, int, int, bool]:
    """Extract raw numeric column into finite/NaN float64 array.

    Returns `(valid_values, n_valid, n_missing, has_inf)`.
    """
    raw = series.to_numpy(allow_copy=True)
    if raw.dtype.kind == "O":
        arr = np.array(
            [float("nan") if x is None else float(x) for x in raw],
            dtype=np.float64,
        )
    else:
        arr = raw.astype(np.float64, copy=False)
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

    raw = col_series.to_numpy(allow_copy=True)
    if raw.dtype.kind == "O":
        arr = np.array(
            [float("nan") if x is None else float(x) for x in raw],
            dtype=np.float64,
        )
    else:
        arr = raw.astype(np.float64, copy=False)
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
    report.callout(safe_slug("error", code), message, level="error", title=title)
    return report


class CircularBaseOptions(BaseModel):
    """Shared Pydantic base config with QML wire unwrapping and period fields."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    period: PeriodMode = Field(default="pi2", alias="period")
    custom_period: float = Field(default=360.0, alias="customPeriod")

    @model_validator(mode="before")
    @classmethod
    def _unwrap_period_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "period" in out:
            p = coerce_single_str(out["period"])
            out["period"] = p if p in ("pi", "pi2", "custom") else "pi2"
        if "customPeriod" in out:
            out["customPeriod"] = coerce_float(out["customPeriod"], 360.0)
        elif "custom_period" in out:
            out["custom_period"] = coerce_float(out["custom_period"], 360.0)
        return out
