"""`CircularStatisticsMultipleSampleTests` analysis for NEO JASP (`jaspCircularNeo`)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
from pydantic import Field, model_validator

import jasp

from ._common import (
    CITATION_CIRCULAR,
    CITATION_HARRISON,
    CITATION_MODULE,
    CircularBaseOptions,
    check_concentration_error,
    coerce_bool,
    coerce_single_str,
    coerce_str_list,
    decode_label,
    emit_error,
    factor_strings,
    is_zero_variance,
    ordered_factor_levels,
    resolve_period,
    safe_slug,
)
from .stats import (
    circular_mean_components,
    harrison_kanji_test,
    normalize_angles,
    watson_wheeler_test,
    watson_williams_test,
)


class CircularMultipleSampleOptions(CircularBaseOptions):
    """Pydantic options matching `CircularStatisticsMultipleSampleTests.qml` and `common/Period.qml`."""

    dependent: str = Field(default="", alias="dependent")
    fixed_factors: list[str] = Field(default_factory=list, alias="fixedFactors")

    watson_williams: bool = Field(default=False, alias="watsonWilliams")
    watson_wheeler: bool = Field(default=True, alias="watsonWheeler")
    harrison_kanji: bool = Field(default=False, alias="harrisonKanji")

    @model_validator(mode="before")
    @classmethod
    def _coerce_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "dependent" in out:
            out["dependent"] = coerce_single_str(out["dependent"])
        if "fixedFactors" in out:
            out["fixedFactors"] = coerce_str_list(out["fixedFactors"])
        elif "fixed_factors" in out:
            out["fixed_factors"] = coerce_str_list(out["fixed_factors"])
        for key, default in (
            ("watsonWilliams", False),
            ("watsonWheeler", True),
            ("harrisonKanji", False),
        ):
            if key in out:
                out[key] = coerce_bool(out[key], default)
        return out


def _extract_dep_and_factor(
    sub: jasp.DatasetView, dep_col: str, fac_col: str
) -> tuple[np.ndarray, list[str | None], list[str], bool]:
    """Return `(dep_float, fac_str_list, ordered_levels, has_inf)`."""
    df = sub.to_polars()
    raw = df[dep_col].to_numpy(allow_copy=True)
    if raw.dtype.kind == "O":
        dep = np.array([float("nan") if x is None else float(x) for x in raw], dtype=np.float64)
    else:
        dep = raw.astype(np.float64, copy=False)
    has_inf = bool(np.any(np.isinf(dep)))
    fac_vals = factor_strings(df[fac_col])
    levels = ordered_factor_levels(df[fac_col])
    return dep, fac_vals, levels, has_inf


@jasp.step(cache="auto")
def _validate_factor_step(
    sub: jasp.DatasetView, dep_col: str, fac_col: str, period_value: float
) -> dict[str, Any]:
    dep, fac_vals, levels, has_inf = _extract_dep_and_factor(sub, dep_col, fac_col)
    if len(levels) < 2:
        return {"error": "factor_levels"}
    if has_inf:
        return {"error": "infinity"}
    for lvl in levels:
        mask = np.array(
            [f == lvl and not math.isnan(float(dep[i])) for i, f in enumerate(fac_vals)],
            dtype=bool,
        )
        vals = dep[mask]
        if vals.size < 1:
            return {"error": "observations", "level": lvl}
        if is_zero_variance(vals):
            return {"error": "variance", "level": lvl}
        rad = normalize_angles(vals, period_value)
        _, rbar, _, _ = circular_mean_components(rad)
        if not math.isfinite(rbar) or abs(rbar - 1.0) < 1e-3:
            return {"error": "concentration", "level": lvl, "rbar": float(rbar)}
    return {"error": None, "levels": levels}


@jasp.step(cache="auto")
def _compute_watson_williams_step(
    sub: jasp.DatasetView, dep_col: str, fac_col: str, period_value: float
) -> dict[str, Any]:
    dep, fac_vals, levels, _has_inf = _extract_dep_and_factor(sub, dep_col, fac_col)
    groups_rad: list[np.ndarray] = []
    for lvl in levels:
        mask = np.array(
            [f == lvl and not math.isnan(float(dep[i])) for i, f in enumerate(fac_vals)],
            dtype=bool,
        )
        groups_rad.append(normalize_angles(dep[mask], period_value))
    return watson_williams_test(groups_rad)


@jasp.step(cache="auto")
def _compute_watson_wheeler_step(
    sub: jasp.DatasetView, dep_col: str, fac_col: str, period_value: float
) -> dict[str, Any]:
    dep, fac_vals, levels, _has_inf = _extract_dep_and_factor(sub, dep_col, fac_col)
    groups_rad: list[np.ndarray] = []
    for lvl in levels:
        mask = np.array(
            [f == lvl and not math.isnan(float(dep[i])) for i, f in enumerate(fac_vals)],
            dtype=bool,
        )
        groups_rad.append(normalize_angles(dep[mask], period_value))
    return watson_wheeler_test(groups_rad)


@jasp.step(cache="auto")
def _compute_harrison_kanji_step(
    sub: jasp.DatasetView, dep_col: str, fac1_col: str, fac2_col: str, period_value: float
) -> dict[str, Any]:
    df = sub.to_polars()
    raw = df[dep_col].to_numpy(allow_copy=True)
    if raw.dtype.kind == "O":
        dep = np.array([float("nan") if x is None else float(x) for x in raw], dtype=np.float64)
    else:
        dep = raw.astype(np.float64, copy=False)
    f1_all = factor_strings(df[fac1_col])
    f2_all = factor_strings(df[fac2_col])
    f1_levels_full = ordered_factor_levels(df[fac1_col])
    f2_levels_full = ordered_factor_levels(df[fac2_col])

    # Leave out rows missing dependent or either factor (matching circtestsmultiplesample.R line 203).
    keep = [
        i
        for i in range(dep.size)
        if not math.isnan(float(dep[i])) and f1_all[i] is not None and f2_all[i] is not None
    ]
    if not keep:
        return {"error": "cells_obs"}

    dep_k = dep[keep]
    f1_k = [f1_all[i] for i in keep]
    f2_k = [f2_all[i] for i in keep]

    # Drop unobserved levels while preserving factor level order.
    f1_set = set(f1_k)
    f2_set = set(f2_k)
    f1_levels = [lv for lv in f1_levels_full if lv in f1_set]
    f2_levels = [lv for lv in f2_levels_full if lv in f2_set]
    if len(f1_levels) < 2 or len(f2_levels) < 2:
        return {"error": "factor_levels"}

    f1_map = {lv: i for i, lv in enumerate(f1_levels)}
    f2_map = {lv: i for i, lv in enumerate(f2_levels)}
    f1_idx = np.array([f1_map[v] for v in f1_k], dtype=np.int64)  # type: ignore[index]
    f2_idx = np.array([f2_map[v] for v in f2_k], dtype=np.int64)  # type: ignore[index]

    for pp in range(len(f1_levels)):
        for qq in range(len(f2_levels)):
            cell = dep_k[(f1_idx == pp) & (f2_idx == qq)]
            if cell.size < 2:
                return {"error": "cells_obs"}
            if is_zero_variance(cell):
                return {"error": "cells_var"}

    dep_rad = normalize_angles(dep_k, period_value)
    return {
        "error": None,
        **harrison_kanji_test(dep_rad, f1_idx, f2_idx, len(f1_levels), len(f2_levels), inter=True),
    }


def _one_way_columns(opts: CircularMultipleSampleOptions) -> list[jasp.TableColumn]:
    cols = [
        jasp.TableColumn(key="fac", label="Cases", type="string", combineAbove=True),
        jasp.TableColumn(key="testName", label="Test", type="string"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
    ]
    if opts.watson_williams:
        cols.extend(
            [
                jasp.TableColumn(key="f", label="F", type="number"),
                jasp.TableColumn(key="df1", label="df1", type="int"),
                jasp.TableColumn(key="df2", label="df2", type="int"),
            ]
        )
    if opts.watson_wheeler:
        cols.extend(
            [
                jasp.TableColumn(key="w", label="W", type="number"),
                jasp.TableColumn(key="df", label="df", type="int"),
            ]
        )
    return cols


def _two_way_columns(large_kappa: bool) -> list[jasp.TableColumn]:
    cols = [
        jasp.TableColumn(key="fac", label="Cases", type="string"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
    ]
    if large_kappa:
        cols.extend(
            [
                jasp.TableColumn(key="f", label="F", type="number"),
                jasp.TableColumn(key="df", label="df", type="int"),
                jasp.TableColumn(key="ss", label="Sum of Square", type="number"),
                jasp.TableColumn(key="ms", label="Mean Square", type="number"),
            ]
        )
    else:
        cols.extend(
            [
                jasp.TableColumn(key="chi", label="χ²", type="number"),
                jasp.TableColumn(key="df", label="df", type="int"),
            ]
        )
    return cols


@jasp.analysis(
    "CircularStatisticsMultipleSampleTests",
    options_model=CircularMultipleSampleOptions,
)
def circular_multiple_sample_tests(
    data: jasp.Dataset, opts: CircularMultipleSampleOptions
) -> jasp.Report:
    """Port of Classic JASP `CircularStatisticsMultipleSampleTests`."""
    report = jasp.Report()
    dep_col = opts.dependent
    fixed_factors = list(opts.fixed_factors)
    want_one_way = bool(opts.watson_williams or opts.watson_wheeler)
    want_hk = bool(opts.harrison_kanji)
    ready = bool(dep_col) and len(fixed_factors) > 0
    ready_hk = bool(dep_col) and len(fixed_factors) >= 2

    one_way_cols = _one_way_columns(opts)
    one_way_base_fns = [
        jasp.Footnote(
            id="note_period",
            text="All statistics are calculated on a normalized period of 2π.",
            target="table",
        )
    ]
    if opts.watson_wheeler:
        one_way_base_fns.append(
            jasp.Footnote(
                id="note_ww_df",
                text="The degrees of freedom of the χ²-distribution to which W is compared.",
                target=jasp.FootnoteTarget(col="df"),
            )
        )
    one_way_base_fns.append(
        jasp.Footnote(
            id="note_citations",
            text=f"References: {CITATION_MODULE} {CITATION_CIRCULAR}",
            target="table",
        )
    )

    if not ready:
        if want_one_way:
            report.table("oneWayAnovaTable", "One-way ANOVA", columns=one_way_cols, rows=[], footnotes=one_way_base_fns)
        if want_hk:
            hk_fns = [
                jasp.Footnote(
                    id="note_hk_period",
                    text="All statistics are calculated on a normalized period of 2π. Estimated κ is 0 (< 2). The respective routine was run.",
                    target="table",
                ),
                jasp.Footnote(
                    id="note_hk_citations",
                    text=f"References: {CITATION_MODULE} {CITATION_CIRCULAR} {CITATION_HARRISON}",
                    target="table",
                ),
            ]
            report.table(
                "twoWayAnovaTable",
                "Two-way ANOVA (Harrison-Kanji Test)",
                columns=_two_way_columns(large_kappa=False),
                rows=[],
                footnotes=hk_fns,
            )
        return report

    try:
        period_value = resolve_period(opts.period, opts.custom_period)
    except ValueError as exc:
        return emit_error(report, "invalid_period", str(exc), title="Invalid Period")

    dep_label = decode_label(data, dep_col)

    # Validate each fixed factor (looping outside @jasp.step for per-factor caching).
    fac_views: list[tuple[str, jasp.DatasetView]] = []
    for fac in fixed_factors:
        jasp.check_cancelled()
        fac_label = decode_label(data, fac)
        sub = data.select([dep_col, fac])
        vchk = _validate_factor_step(sub, dep_col, fac, period_value)
        err = vchk["error"]
        if err == "factor_levels":
            return emit_error(report, "factor_levels", f"Factor {fac_label} must have at least 2 levels.")
        if err == "infinity":
            return emit_error(report, "infinity", f"Dependent variable {dep_label} contains infinity values.")
        if err == "observations":
            return emit_error(
                report,
                "observations",
                f"Dependent variable {dep_label} has fewer than 1 valid observation in level {vchk['level']} of factor {fac_label}.",
            )
        if err == "variance":
            return emit_error(
                report,
                "variance",
                f"Dependent variable {dep_label} has zero variance in level {vchk['level']} of factor {fac_label}.",
            )
        if err == "concentration":
            msg = check_concentration_error(float(vchk["rbar"]), dep_label, None)
            return emit_error(
                report,
                "concentration",
                f"The data of the dependent variable {dep_label} grouped on factor {fac_label} "
                "exceeds the tolerance for the concentration. The data shows almost zero variance. "
                "Did you maybe specify the wrong period?"
                if msg
                else "",
            )
        fac_views.append((fac, sub))

    if want_one_way:
        rows: list[dict[str, Any]] = []
        fns = list(one_way_base_fns)
        for fi, (fac, sub) in enumerate(fac_views):
            fac_label = decode_label(data, fac)
            if opts.watson_williams:
                res = _compute_watson_williams_step(sub, dep_col, fac, period_value)
                row: dict[str, Any] = {
                    "fac": fac_label,
                    "testName": "Watson-Williams",
                    "p": float(res["p"]),
                    "f": float(res["f"]),
                    "df1": int(res["df1"]),
                    "df2": int(res["df2"]),
                }
                if opts.watson_wheeler:
                    row["w"] = None
                    row["df"] = None
                rows.append(row)
                eq_p = float(res["equal_kappa_p"])
                if math.isfinite(eq_p) and eq_p < 0.05:
                    fns.append(
                        jasp.Footnote(
                            id=safe_slug("warn_ww_kappa", str(fi), fac_label),
                            text=(
                                f"Warning. Concentration parameters ({res['kappas_str']}) not equal "
                                f"between the groups of factor {fac_label}. "
                                "The Watson-Williams test might not be applicable."
                            ),
                            target="table",
                        )
                    )
            if opts.watson_wheeler:
                res = _compute_watson_wheeler_step(sub, dep_col, fac, period_value)
                row = {
                    "fac": fac_label,
                    "testName": "Watson-Wheeler",
                    "p": float(res["p"]),
                    "w": float(res["w"]),
                    "df": int(res["df"]),
                }
                if opts.watson_williams:
                    row["f"] = None
                    row["df1"] = None
                    row["df2"] = None
                rows.append(row)
                if not bool(res["has_ten_per_group"]):
                    fns.append(
                        jasp.Footnote(
                            id=safe_slug("warn_ww_n", str(fi), fac_label),
                            text=(
                                f"Warning. Some groups of factor {fac_label} contain less than 10 "
                                "measurements. The Watson-Wheeler test might not be applicable."
                            ),
                            target="table",
                        )
                    )
                if bool(res["has_ties"]):
                    fns.append(
                        jasp.Footnote(
                            id=safe_slug("note_ww_ties", str(fi), fac_label),
                            text=(
                                "Tied circular observations were assigned deterministic average ranks "
                                "for the Watson-Wheeler test."
                            ),
                            target="table",
                        )
                    )

        report.table("oneWayAnovaTable", "One-way ANOVA", columns=one_way_cols, rows=rows, footnotes=fns)

    if want_hk:
        if not ready_hk:
            hk_fns = [
                jasp.Footnote(
                    id="note_hk_period",
                    text="All statistics are calculated on a normalized period of 2π. Estimated κ is 0 (< 2). The respective routine was run.",
                    target="table",
                ),
                jasp.Footnote(
                    id="note_hk_citations",
                    text=f"References: {CITATION_MODULE} {CITATION_CIRCULAR} {CITATION_HARRISON}",
                    target="table",
                ),
            ]
            report.table(
                "twoWayAnovaTable",
                "Two-way ANOVA (Harrison-Kanji Test)",
                columns=_two_way_columns(large_kappa=False),
                rows=[],
                footnotes=hk_fns,
            )
            return report

        fac1, fac2 = fixed_factors[0], fixed_factors[1]
        fac1_label = decode_label(data, fac1)
        fac2_label = decode_label(data, fac2)
        sub_hk = data.select([dep_col, fac1, fac2])
        hk = _compute_harrison_kanji_step(sub_hk, dep_col, fac1, fac2, period_value)
        if hk["error"] == "cells_obs":
            return emit_error(
                report,
                "hk_observations",
                "Harrison-Kanji test requires at least 2 complete observations in each cell.",
            )
        if hk["error"] == "cells_var":
            return emit_error(
                report,
                "hk_variance",
                "Harrison-Kanji test requires non-zero variance in each cell.",
            )
        if hk["error"] == "factor_levels":
            return emit_error(
                report,
                "hk_factor_levels",
                "Harrison-Kanji test requires at least 2 observed levels for each of the first two factors after removing missing rows.",
            )

        kappa = float(hk["estimated_kappa"])
        large_kappa = kappa > 2.0
        hk_cols = _two_way_columns(large_kappa=large_kappa)
        cmp_str = "> 2" if large_kappa else "< 2"
        hk_fns = [
            jasp.Footnote(
                id="note_hk_period",
                text=f"All statistics are calculated on a normalized period of 2π. Estimated κ is {round(kappa, 2):g} ({cmp_str}). The respective routine was run.",
                target="table",
            ),
            jasp.Footnote(
                id="note_hk_citations",
                text=f"References: {CITATION_MODULE} {CITATION_CIRCULAR} {CITATION_HARRISON}",
                target="table",
            ),
        ]
        hk_rows: list[dict[str, Any]] = [
            {"fac": fac1_label, **hk["fac1"]},
            {"fac": fac2_label, **hk["fac2"]},
            {"fac": "Interaction", **hk["inter"]},
        ]
        if large_kappa:
            hk_rows.append({"fac": "Residual", "p": None, "f": None, **hk["residual"]})

        report.table(
            "twoWayAnovaTable",
            "Two-way ANOVA (Harrison-Kanji Test)",
            columns=hk_cols,
            rows=hk_rows,
            footnotes=hk_fns,
        )

    return report
