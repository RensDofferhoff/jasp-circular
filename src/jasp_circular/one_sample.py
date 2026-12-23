"""`CircularStatisticsOneSampleTests` analysis for NEO JASP (`jaspCircularNeo`)."""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field, model_validator

import jasp

from ._common import (
    CITATION_CIRCULAR,
    CITATION_LOCKHART,
    CITATION_MODULE,
    CITATION_RAO,
    AlphaChoice,
    CircularBaseOptions,
    check_concentration_error,
    coerce_alpha_str,
    coerce_bool,
    coerce_float,
    coerce_single_str,
    coerce_str_list,
    decode_label,
    emit_error,
    extract_group_series,
    is_zero_variance,
    ordered_factor_levels,
    resolve_period,
    safe_slug,
)
from .stats import (
    circular_mean_components,
    modified_rayleigh_test,
    normalize_angles,
    rao_spacing_test,
    rayleigh_test,
    watson_von_mises_test,
)


class CircularOneSampleOptions(CircularBaseOptions):
    """Pydantic options matching `CircularStatisticsOneSampleTests.qml` and `common/Period.qml`."""

    variables: list[str] = Field(default_factory=list, alias="variables")
    split_variable: str = Field(default="", alias="splitVariable")

    rao: bool = Field(default=True, alias="rao")
    rao_alpha: AlphaChoice = Field(default="0.01", alias="raoAlpha")
    rayleigh: bool = Field(default=False, alias="rayleigh")
    modified_rayleigh: bool = Field(default=False, alias="modifiedRayleigh")
    test_value: float = Field(default=180.0, alias="testValue")

    von_mises_check: bool = Field(default=False, alias="vonMisesCheck")
    von_mises_check_alpha: AlphaChoice = Field(default="0.01", alias="vonMisesCheckAlpha")

    @model_validator(mode="before")
    @classmethod
    def _coerce_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "variables" in out:
            out["variables"] = coerce_str_list(out["variables"])
        if "splitVariable" in out:
            out["splitVariable"] = coerce_single_str(out["splitVariable"])
        elif "split_variable" in out:
            out["split_variable"] = coerce_single_str(out["split_variable"])
        for key, default in (
            ("rao", True),
            ("rayleigh", False),
            ("modifiedRayleigh", False),
            ("vonMisesCheck", False),
        ):
            if key in out:
                out[key] = coerce_bool(out[key], default)
        if "raoAlpha" in out:
            out["raoAlpha"] = coerce_alpha_str(out["raoAlpha"], "0.01")
        elif "rao_alpha" in out:
            out["rao_alpha"] = coerce_alpha_str(out["rao_alpha"], "0.01")
        if "vonMisesCheckAlpha" in out:
            out["vonMisesCheckAlpha"] = coerce_alpha_str(out["vonMisesCheckAlpha"], "0.01")
        elif "von_mises_check_alpha" in out:
            out["von_mises_check_alpha"] = coerce_alpha_str(out["von_mises_check_alpha"], "0.01")
        if "testValue" in out:
            out["testValue"] = coerce_float(out["testValue"], 180.0)
        elif "test_value" in out:
            out["test_value"] = coerce_float(out["test_value"], 180.0)
        return out


@jasp.step(cache="auto")
def _validate_one_sample_slice(
    sub: jasp.DatasetView,
    var_col: str,
    period_value: float,
    level_col: str | None,
    level_val: str | None,
    need_rao: bool,
    need_vm: bool,
) -> dict[str, Any]:
    """Validate a single variable (and optional split level) before running tests."""
    values, _rids, n_valid, _n_missing, has_inf = extract_group_series(
        sub, var_col, level_col=level_col, level_val=level_val
    )
    if has_inf:
        return {"error": "infinity"}
    if n_valid < 1:
        return {"error": "observations_1"}
    if need_rao and n_valid < 4:
        return {"error": "observations_4"}
    if need_vm and is_zero_variance(values):
        return {"error": "variance"}
    rad = normalize_angles(values, period_value)
    _, rbar, _, _ = circular_mean_components(rad)
    return {"error": None, "n": n_valid, "rbar": float(rbar)}


@jasp.step(cache="auto")
def _compute_rao_step(
    sub: jasp.DatasetView,
    var_col: str,
    period_value: float,
    alpha: float,
    level_col: str | None = None,
    level_val: str | None = None,
) -> dict[str, Any]:
    values, _rids, _nv, _nm, _hi = extract_group_series(
        sub, var_col, level_col=level_col, level_val=level_val
    )
    rad = normalize_angles(values, period_value)
    return rao_spacing_test(rad, alpha=alpha)


@jasp.step(cache="auto")
def _compute_rayleigh_step(
    sub: jasp.DatasetView,
    var_col: str,
    period_value: float,
    level_col: str | None = None,
    level_val: str | None = None,
) -> dict[str, Any]:
    values, _rids, _nv, _nm, _hi = extract_group_series(
        sub, var_col, level_col=level_col, level_val=level_val
    )
    rad = normalize_angles(values, period_value)
    return rayleigh_test(rad)


@jasp.step(cache="auto")
def _compute_v_test_step(
    sub: jasp.DatasetView,
    var_col: str,
    period_value: float,
    test_value: float,
    level_col: str | None = None,
    level_val: str | None = None,
) -> dict[str, Any]:
    values, _rids, _nv, _nm, _hi = extract_group_series(
        sub, var_col, level_col=level_col, level_val=level_val
    )
    rad = normalize_angles(values, period_value)
    return modified_rayleigh_test(rad, test_value=test_value, period=period_value)


@jasp.step(cache="auto")
def _compute_von_mises_step(
    sub: jasp.DatasetView,
    var_col: str,
    period_value: float,
    alpha: float,
    level_col: str | None = None,
    level_val: str | None = None,
) -> dict[str, Any]:
    values, _rids, _nv, _nm, _hi = extract_group_series(
        sub, var_col, level_col=level_col, level_val=level_val
    )
    rad = normalize_angles(values, period_value)
    try:
        return {"error": None, **watson_von_mises_test(rad, alpha=alpha)}
    except ValueError as exc:
        return {"error": str(exc)}


def _uniformity_columns(opts: CircularOneSampleOptions, wants_split: bool) -> list[jasp.TableColumn]:
    cols = [jasp.TableColumn(key="variable", label="Variable", type="string", combineAbove=True)]
    if wants_split:
        cols.append(jasp.TableColumn(key="level", label="Level", type="string", combineAbove=True))
    cols.append(jasp.TableColumn(key="testName", label="Test", type="string"))
    if opts.rayleigh or opts.modified_rayleigh:
        cols.append(jasp.TableColumn(key="p", label="p", type="pvalue"))
    if opts.rao:
        cols.append(jasp.TableColumn(key="alpha", label="α", type="number"))
        cols.append(jasp.TableColumn(key="criticalValue", label="Critical", type="number"))
    cols.append(jasp.TableColumn(key="statistic", label="Statistic", type="number"))
    return cols


def _von_mises_columns(wants_split: bool) -> list[jasp.TableColumn]:
    cols = [jasp.TableColumn(key="variable", label="Variable", type="string", combineAbove=True)]
    if wants_split:
        cols.append(jasp.TableColumn(key="level", label="Level", type="string", combineAbove=True))
    cols.extend(
        [
            jasp.TableColumn(key="alpha", label="α", type="number"),
            jasp.TableColumn(key="critical", label="Critical", type="number"),
            jasp.TableColumn(key="statistic", label="U²", type="number"),
            jasp.TableColumn(key="kappa", label="Est. κ", type="number"),
        ]
    )
    return cols


@jasp.analysis("CircularStatisticsOneSampleTests", options_model=CircularOneSampleOptions)
def circular_one_sample_tests(data: jasp.Dataset, opts: CircularOneSampleOptions) -> jasp.Report:
    """Port of Classic JASP `CircularStatisticsOneSampleTests`."""
    report = jasp.Report()
    variables = list(opts.variables)
    split_col = opts.split_variable
    wants_split = bool(split_col)
    need_uniformity = bool(opts.rao or opts.rayleigh or opts.modified_rayleigh)
    need_vm = bool(opts.von_mises_check)

    unif_cols = _uniformity_columns(opts, wants_split)
    vm_cols = _von_mises_columns(wants_split)

    unif_base_fns = [
        jasp.Footnote(
            id="note_period",
            text="All statistics are calculated on a normalized period of 2π.",
            target="table",
        ),
        jasp.Footnote(
            id="note_citations",
            text=f"References: {CITATION_MODULE} {CITATION_CIRCULAR} {CITATION_RAO}",
            target="table",
        ),
    ]
    vm_base_fns = [
        jasp.Footnote(
            id="note_vm_alpha",
            text=f"The test is run with α = {opts.von_mises_check_alpha}, so please compare the statistics to the critical value.",
            target="table",
        ),
        jasp.Footnote(
            id="note_vm_citations",
            text=f"References: {CITATION_MODULE} {CITATION_CIRCULAR} {CITATION_LOCKHART}",
            target="table",
        ),
    ]

    if not variables:
        if need_uniformity:
            report.table("oneSampleTable", "Uniformity Tests", columns=unif_cols, rows=[], footnotes=unif_base_fns)
        if need_vm:
            report.table("vonMisesCheckTable", "Von Mises Assumption Check", columns=vm_cols, rows=[], footnotes=vm_base_fns)
        return report

    try:
        period_value = resolve_period(opts.period, opts.custom_period)
    except ValueError as exc:
        return emit_error(report, "invalid_period", str(exc), title="Invalid Period")

    split_levels: list[str] = []
    if wants_split:
        split_df = data.select([split_col]).to_polars()
        split_levels = ordered_factor_levels(split_df[split_col])
        if len(split_levels) < 1:
            return emit_error(
                report,
                "factor_levels",
                f"Factor {decode_label(data, split_col)} contains fewer than 1 level.",
            )

    slices: list[tuple[str, str | None, jasp.DatasetView]] = []
    for var in variables:
        var_label = decode_label(data, var)
        if wants_split:
            sub = data.select([var, split_col])
            for lvl in split_levels:
                jasp.check_cancelled()
                vchk = _validate_one_sample_slice(
                    sub, var, period_value, split_col, lvl, opts.rao, opts.von_mises_check
                )
                err = vchk["error"]
                if err == "infinity":
                    return emit_error(report, "infinity", f"Variable {var_label} contains infinity values in level {lvl}.")
                if err == "observations_1":
                    return emit_error(report, "observations", f"Variable {var_label} has fewer than 1 valid observation in level {lvl}.")
                if err == "observations_4":
                    return emit_error(report, "observations", f"Rao's spacing test requires at least 4 valid observations for {var_label} in level {lvl}.")
                if err == "variance":
                    return emit_error(report, "variance", f"Variable {var_label} has zero variance in level {lvl}.")
                conc_msg = check_concentration_error(float(vchk["rbar"]), var_label, lvl)
                if conc_msg is not None:
                    return emit_error(report, "concentration", conc_msg)
                slices.append((var, lvl, sub))
        else:
            sub = data.select([var])
            vchk = _validate_one_sample_slice(
                sub, var, period_value, None, None, opts.rao, opts.von_mises_check
            )
            err = vchk["error"]
            if err == "infinity":
                return emit_error(report, "infinity", f"Variable {var_label} contains infinity values.")
            if err == "observations_1":
                return emit_error(report, "observations", f"Variable {var_label} has fewer than 1 valid observation.")
            if err == "observations_4":
                return emit_error(report, "observations", f"Rao's spacing test requires at least 4 valid observations for {var_label}.")
            if err == "variance":
                return emit_error(report, "variance", f"Variable {var_label} has zero variance.")
            conc_msg = check_concentration_error(float(vchk["rbar"]), var_label)
            if conc_msg is not None:
                return emit_error(report, "concentration", conc_msg)
            slices.append((var, None, sub))

    if need_uniformity:
        rows: list[dict[str, Any]] = []
        fns = list(unif_base_fns)
        rao_alpha_f = float(opts.rao_alpha)
        rao_fn_text = f"The Rao spacing test was run with α = {opts.rao_alpha}, so please compare the statistics to the critical value."
        for si, (var, lvl, sub) in enumerate(slices):
            var_label = decode_label(data, var)
            lcol = split_col if wants_split else None
            if opts.rao:
                res = _compute_rao_step(sub, var, period_value, rao_alpha_f, lcol, lvl)
                row: dict[str, Any] = {
                    "variable": var_label,
                    "testName": "Rao's spacing",
                    "alpha": float(res["alpha"]),
                    "criticalValue": float(res["critical_value"]),
                    "statistic": float(res["statistic"]),
                }
                if wants_split:
                    row["level"] = lvl
                if opts.rayleigh or opts.modified_rayleigh:
                    row["p"] = None
                ridx = len(rows)
                rows.append(row)
                fns.append(
                    jasp.Footnote(
                        id=safe_slug("fn_rao", str(si), var_label, lvl or ""),
                        text=rao_fn_text,
                        target=jasp.FootnoteTarget(row=ridx, col="testName"),
                    )
                )
            if opts.rayleigh:
                res = _compute_rayleigh_step(sub, var, period_value, lcol, lvl)
                row = {
                    "variable": var_label,
                    "testName": "Rayleigh",
                    "p": float(res["p"]),
                    "statistic": float(res["statistic"]),
                }
                if wants_split:
                    row["level"] = lvl
                if opts.rao:
                    row["alpha"] = None
                    row["criticalValue"] = None
                rows.append(row)
            if opts.modified_rayleigh:
                res = _compute_v_test_step(sub, var, period_value, opts.test_value, lcol, lvl)
                row = {
                    "variable": var_label,
                    "testName": f"V against {opts.test_value:g}",
                    "p": float(res["p"]),
                    "statistic": float(res["statistic"]),
                }
                if wants_split:
                    row["level"] = lvl
                if opts.rao:
                    row["alpha"] = None
                    row["criticalValue"] = None
                rows.append(row)

        report.table("oneSampleTable", "Uniformity Tests", columns=unif_cols, rows=rows, footnotes=fns)

    if need_vm:
        vm_rows: list[dict[str, Any]] = []
        vm_fns = list(vm_base_fns)
        vm_alpha_f = float(opts.von_mises_check_alpha)
        for si, (var, lvl, sub) in enumerate(slices):
            var_label = decode_label(data, var)
            lcol = split_col if wants_split else None
            res = _compute_von_mises_step(sub, var, period_value, vm_alpha_f, lcol, lvl)
            if res["error"] is not None:
                return emit_error(report, "von_mises_kappa", str(res["error"]))
            row = {
                "variable": var_label,
                "alpha": float(res["alpha"]),
                "critical": float(res["critical"]),
                "statistic": float(res["statistic"]),
                "kappa": float(res["kappa"]),
            }
            if wants_split:
                row["level"] = lvl
            ridx = len(vm_rows)
            vm_rows.append(row)
            if float(res["kappa"]) < 1.0:
                vm_fns.append(
                    jasp.Footnote(
                        id=safe_slug("fn_kappa", str(si), var_label, lvl or ""),
                        text="Do not trust a significant result where κ is small (< 1). The data could rather be uniform.",
                        target=jasp.FootnoteTarget(row=ridx, col="kappa"),
                    )
                )

        report.table("vonMisesCheckTable", "Von Mises Assumption Check", columns=vm_cols, rows=vm_rows, footnotes=vm_fns)

    return report
