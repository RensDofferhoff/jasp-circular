"""`CircularStatisticsDescriptives` analysis for NEO JASP (`jaspCircularNeo`)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import Field, model_validator

import jasp

from ._common import (
    CITATION_CIRCULAR,
    CITATION_MODULE,
    CircularBaseOptions,
    coerce_bool,
    coerce_single_str,
    coerce_str_list,
    decode_label,
    emit_error,
    extract_group_series,
    ordered_factor_levels,
    resolve_period,
    safe_slug,
)
from .plots import build_circular_distribution_plot
from .stats import compute_circular_descriptives


class CircularDescriptivesOptions(CircularBaseOptions):
    """Pydantic options matching `CircularStatisticsDescriptives.qml` and `common/Period.qml`."""

    variables: list[str] = Field(default_factory=list, alias="variables")
    split_variable: str = Field(default="", alias="splitVariable")

    distribution_plot: bool = Field(default=False, alias="distributionPlot")
    distribution_plot_point_stack: bool = Field(default=False, alias="distributionPlotPointStack")
    distribution_plot_mean_vector: bool = Field(default=False, alias="distributionPlotMeanVector")
    distribution_plot_histogram: bool = Field(default=False, alias="distributionPlotHistogram")

    mean_direction: bool = Field(default=True, alias="meanDirection")
    mean_length: bool = Field(default=False, alias="meanLength")
    median: bool = Field(default=False, alias="median")
    standard_deviation: bool = Field(default=True, alias="standardDeviation")
    variance: bool = Field(default=False, alias="variance")
    circ_range: bool = Field(default=False, alias="range")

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
            ("distributionPlot", False),
            ("distributionPlotPointStack", False),
            ("distributionPlotMeanVector", False),
            ("distributionPlotHistogram", False),
            ("meanDirection", True),
            ("meanLength", False),
            ("median", False),
            ("standardDeviation", True),
            ("variance", False),
            ("range", False),
        ):
            if key in out:
                out[key] = coerce_bool(out[key], default)
        return out


@jasp.step(cache="auto")
def _compute_var_level_descriptives(
    sub: jasp.DatasetView,
    var_col: str,
    period_value: float,
    level_col: str | None = None,
    level_val: str | None = None,
) -> dict[str, Any]:
    """Per-variable (and per-level) circular descriptives step with minimal column projection."""
    values, row_ids, n_valid, n_missing, has_inf = extract_group_series(
        sub, var_col, level_col=level_col, level_val=level_val
    )
    if has_inf:
        return {"error_code": "infinity", "n_valid": n_valid, "n_missing": n_missing}
    if n_valid < 1:
        return {"error_code": "observations", "n_valid": n_valid, "n_missing": n_missing}

    stats_res = compute_circular_descriptives(values, n_missing, period_value)
    return {
        "error_code": None,
        "n_valid": stats_res.n_valid,
        "n_missing": stats_res.n_missing,
        "mean_direction": stats_res.mean_direction,
        "mean_length": stats_res.mean_length,
        "median": stats_res.median,
        "std_dev": stats_res.std_dev,
        "variance": stats_res.variance,
        "range": stats_res.circ_range,
        "kappa_mle": stats_res.kappa_mle,
        "mean_rad": stats_res.mean_rad,
        "ci_lower": stats_res.ci_lower,
        "ci_upper": stats_res.ci_upper,
        "values": values.tolist(),
        "row_ids": row_ids.tolist(),
    }


def _stat_definitions(opts: CircularDescriptivesOptions) -> list[tuple[str, str, str, bool]]:
    """Ordered `(key, label, col_type, original_period_scale)` matching `circdescriptives.R`."""
    defs: list[tuple[str, str, str, bool]] = [
        ("n_valid", "Valid", "int", False),
        ("n_missing", "Missing", "int", False),
    ]
    if opts.mean_direction:
        defs.append(("mean_direction", "Mean Direction", "number", True))
    if opts.mean_length:
        defs.append(("mean_length", "Mean Resultant Length", "number", False))
    if opts.median:
        defs.append(("median", "Median", "number", True))
    if opts.standard_deviation:
        defs.append(("std_dev", "Standard Deviation", "number", False))
    if opts.variance:
        defs.append(("variance", "Variance", "number", False))
    if opts.circ_range:
        defs.append(("range", "Range", "number", True))
    return defs


def _format_cell_value(val: Any, col_type: str) -> Any:
    if val is None:
        return None
    if col_type == "int":
        return int(val)
    f = float(val)
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "Inf" if f > 0 else "-Inf"
    return f


def _base_footnotes(opts: CircularDescriptivesOptions) -> list[jasp.Footnote]:
    fns = [
        jasp.Footnote(
            id="note_period",
            text="If not stated otherwise, all values are calculated on a normalized period of 2π.",
            target="table",
        )
    ]
    if opts.period != "pi2":
        fns.append(
            jasp.Footnote(
                id="note_original_period",
                text="Value is shown with respect to the original period.",
                target=jasp.FootnoteTarget(col="statistic"),
            )
        )
    fns.append(
        jasp.Footnote(
            id="note_citations",
            text=f"References: {CITATION_MODULE} {CITATION_CIRCULAR}",
            target="table",
        )
    )
    return fns


@jasp.analysis("CircularStatisticsDescriptives", options_model=CircularDescriptivesOptions)
def circular_descriptives(data: jasp.Dataset, opts: CircularDescriptivesOptions) -> jasp.Report:
    """Port of Classic JASP `CircularStatisticsDescriptives`."""
    report = jasp.Report()
    variables = list(opts.variables)
    split_col = opts.split_variable
    wants_split = bool(split_col)

    stat_defs = _stat_definitions(opts)
    footnotes = _base_footnotes(opts)

    if not variables:
        cols = [jasp.TableColumn(key="statistic", label="", type="string")]
        report.table("circularDescriptivesTable", "Circular Descriptives", columns=cols, rows=[], footnotes=footnotes)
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

    # Loop OUTSIDE @jasp.step so adding/removing a variable reuses cached steps for untouched items.
    computed: list[tuple[str, str | None, dict[str, Any]]] = []
    for var in variables:
        jasp.check_cancelled()
        var_label = decode_label(data, var)
        if wants_split:
            sub = data.select([var, split_col])
            for lvl in split_levels:
                jasp.check_cancelled()
                res = _compute_var_level_descriptives(
                    sub, var, period_value, level_col=split_col, level_val=lvl
                )
                if res["error_code"] == "infinity":
                    return emit_error(
                        report,
                        "infinity",
                        f"Variable {var_label} contains infinity values in level {lvl}.",
                    )
                if res["error_code"] == "observations":
                    return emit_error(
                        report,
                        "observations",
                        f"Variable {var_label} has fewer than 1 valid observation in level {lvl}.",
                    )
                computed.append((var, lvl, res))
        else:
            sub = data.select([var])
            res = _compute_var_level_descriptives(sub, var, period_value)
            if res["error_code"] == "infinity":
                return emit_error(report, "infinity", f"Variable {var_label} contains infinity values.")
            if res["error_code"] == "observations":
                return emit_error(report, "observations", f"Variable {var_label} has fewer than 1 valid observation.")
            computed.append((var, None, res))

    # Build transposed APA table (`casesAcrossColumns`: stats as rows, variable/level as columns).
    table_cols: list[jasp.TableColumn] = [jasp.TableColumn(key="statistic", label="", type="string")]
    col_keys: list[str] = []
    for idx, (var, lvl, _res) in enumerate(computed):
        var_label = decode_label(data, var)
        if wants_split and lvl is not None:
            ckey = f"c_{idx}"
            table_cols.append(jasp.TableColumn(key=ckey, label=lvl, type="number", overtitle=var_label))
        else:
            ckey = f"c_{idx}"
            table_cols.append(jasp.TableColumn(key=ckey, label=var_label, type="number"))
        col_keys.append(ckey)

    rows: list[dict[str, Any]] = []
    row_fns: list[jasp.Footnote] = list(footnotes)
    for row_idx, (skey, slabel, stype, is_orig_scale) in enumerate(stat_defs):
        row: dict[str, Any] = {"statistic": slabel}
        for ckey, (_var, _lvl, res) in zip(col_keys, computed):
            row[ckey] = _format_cell_value(res[skey], stype)
        rows.append(row)
        if opts.period != "pi2" and is_orig_scale:
            row_fns.append(
                jasp.Footnote(
                    id=f"fn_orig_{skey}",
                    text="Value is shown with respect to the original period.",
                    target=jasp.FootnoteTarget(row=row_idx, col="statistic"),
                )
            )
    if opts.period != "pi2":
        row_fns = [fn for fn in row_fns if fn.id != "note_original_period"]

    report.table(
        "circularDescriptivesTable",
        "Circular Descriptives",
        columns=table_cols,
        rows=rows,
        footnotes=row_fns,
    )

    if opts.distribution_plot:
        def _plot_node(pid: str, ptitle: str, res_item: dict[str, Any], vlabel: str) -> jasp.VegaLitePlotNode:
            chart = build_circular_distribution_plot(
                np.asarray(res_item["values"], dtype=np.float64),
                period=period_value,
                mean_rad=float(res_item["mean_rad"]),
                mean_length=float(res_item["mean_length"]),
                var_label=vlabel,
                row_ids=np.asarray(res_item["row_ids"], dtype=np.int64),
                stack_points=opts.distribution_plot_point_stack,
                show_mean_vector=opts.distribution_plot_mean_vector,
                show_histogram=opts.distribution_plot_histogram,
                size=320,
            )
            return jasp.Report().plot(pid, ptitle, chart, width=320, height=320)

        plot_children: list[jasp.ResultNode] = []
        if wants_split:
            for vi, var in enumerate(variables):
                var_label = decode_label(data, var)
                var_sec_id = safe_slug("plots_var", str(vi), var_label)
                lvl_nodes: list[jasp.ResultNode] = []
                for li, lvl in enumerate(split_levels):
                    match = next(res for v, lv, res in computed if v == var and lv == lvl)
                    plot_id = safe_slug("plots_dist", str(vi), var_label, str(li), lvl)
                    lvl_nodes.append(_plot_node(plot_id, lvl, match, var_label))
                plot_children.append(
                    jasp.SectionNode(id=var_sec_id, title=var_label, children=lvl_nodes)
                )
        else:
            for vi, (var, _lvl, res) in enumerate(computed):
                var_label = decode_label(data, var)
                plot_id = safe_slug("plots_dist", str(vi), var_label)
                plot_children.append(_plot_node(plot_id, var_label, res, var_label))
        report.section("plots", "Circular Descriptives Plots", plot_children)

    return report
