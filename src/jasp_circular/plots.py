"""Theme-free Vega-Lite v6 circular distribution plots built with Altair."""

from __future__ import annotations

import math

import altair as alt
import numpy as np
import polars as pl

from .stats import TWO_PI, normalize_angles

_RING_POINTS = 121
_STACK_BINS = 99
_HIST_BINS = 20
_STACK_STEP = 0.075


def _format_period_tick(value: float) -> str:
    if abs(value) < 1e-12:
        return "0"
    rounded = round(value, 2)
    if abs(rounded - round(rounded)) < 1e-9:
        return str(int(round(rounded)))
    return f"{rounded:g}"


def _polar_to_xy(theta: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert polar `(theta, r)` to Cartesian `(x, y)` with 0 at 12 o'clock clockwise."""
    return r * np.sin(theta), r * np.cos(theta)


def build_circular_distribution_plot(
    raw_values: np.ndarray,
    *,
    period: float,
    mean_rad: float,
    mean_length: float,
    var_label: str,
    row_ids: np.ndarray | None = None,
    stack_points: bool = False,
    show_mean_vector: bool = False,
    show_histogram: bool = False,
    size: int = 320,
) -> alt.Chart:
    """Build a crisp, theme-free square Vega-Lite v6 circular distribution plot.

    Matches Classic `circdescriptives.R` layout (`0` at 12 o'clock clockwise, cardinal labels
    for `0`, `P/4`, `P/2`, `3P/4`, optional stacked dots on 99 bins, optional 20-bin sqrt-scaled
    rose histogram, and optional mean resultant vector arrow).
    """
    rad = normalize_angles(raw_values, period)
    finite_mask = np.isfinite(rad) & np.isfinite(raw_values)
    rad = rad[finite_mask]
    orig = raw_values[finite_mask]
    rids = row_ids[finite_mask] if row_ids is not None else np.arange(rad.size, dtype=np.int64)

    # Point coordinates (optionally stacked across 99 bins matching `circdescriptives.R`).
    radii = np.ones(rad.size, dtype=np.float64)
    plot_rad = rad.copy()
    if stack_points and rad.size > 0:
        edges = np.linspace(0.0, TWO_PI, _STACK_BINS + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        bin_idx = np.clip(np.searchsorted(edges, rad, side="right") - 1, 0, _STACK_BINS - 1)
        plot_rad = mids[bin_idx]
        seen: dict[int, int] = {}
        for i, b in enumerate(bin_idx.tolist()):
            k = seen.get(b, 0)
            radii[i] = 1.0 + k * _STACK_STEP
            seen[b] = k + 1

    max_r = float(np.max(radii)) if radii.size > 0 else 1.0
    label_r = max_r + 0.16
    lim = label_r + 0.16

    x_scale = alt.Scale(domain=[-lim, lim], nice=False)
    y_scale = alt.Scale(domain=[-lim, lim], nice=False)
    x_enc = alt.X("x:Q", scale=x_scale, axis=None)
    y_enc = alt.Y("y:Q", scale=y_scale, axis=None)

    layers: list[alt.Chart] = []

    # 1. Outer unit-circle reference ring (r = 0.95) + 4 cardinal ticks from center and ring.
    ring_theta = np.linspace(0.0, TWO_PI, _RING_POINTS)
    ring_x, ring_y = _polar_to_xy(ring_theta, np.full(_RING_POINTS, 0.95))
    ring_df = pl.DataFrame({"x": ring_x, "y": ring_y, "pt": np.arange(_RING_POINTS, dtype=np.int64)})
    layers.append(
        alt.Chart(ring_df)
        .mark_line(clip=True, strokeWidth=1.0, opacity=0.7)
        .encode(x=x_enc, y=y_enc, order=alt.Order("pt:Q"))
    )

    tick_rows: list[dict[str, float | str]] = []
    for k, angle in enumerate((0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)):
        sa, ca = math.sin(angle), math.cos(angle)
        tick_rows.append({"x": 0.0, "y": 0.0, "x2": 0.10 * sa, "y2": 0.10 * ca, "seg": f"c{k}"})
        tick_rows.append({"x": 0.91 * sa, "y": 0.91 * ca, "x2": 0.95 * sa, "y2": 0.95 * ca, "seg": f"o{k}"})
    ticks_df = pl.DataFrame(tick_rows)
    layers.append(
        alt.Chart(ticks_df)
        .mark_rule(clip=True, strokeWidth=1.0, opacity=0.7)
        .encode(x=x_enc, y=y_enc, x2="x2:Q", y2="y2:Q")
    )

    # 2. Optional 20-bin circular rose histogram (sqrt(ncount) * 0.9 matching `circdescriptives.R`).
    if show_histogram and rad.size > 0:
        hist_counts, hist_edges = np.histogram(rad, bins=_HIST_BINS, range=(0.0, TWO_PI))
        max_cnt = int(np.max(hist_counts))
        if max_cnt > 0:
            wedge_rows: list[dict[str, float | int | str]] = []
            arc_steps = 8
            for b, cnt in enumerate(hist_counts.tolist()):
                if cnt <= 0:
                    continue
                h = math.sqrt(cnt / max_cnt) * 0.90
                a0 = float(hist_edges[b])
                a1 = float(hist_edges[b + 1])
                arc_thetas = np.linspace(a0, a1, arc_steps)
                wedge_rows.append({"x": 0.0, "y": 0.0, "bin": f"b{b}", "pt": 0})
                for j, th in enumerate(arc_thetas.tolist(), start=1):
                    wedge_rows.append({"x": h * math.sin(th), "y": h * math.cos(th), "bin": f"b{b}", "pt": j})
                wedge_rows.append({"x": 0.0, "y": 0.0, "bin": f"b{b}", "pt": arc_steps + 1})
            hist_df = pl.DataFrame(wedge_rows)
            layers.append(
                alt.Chart(hist_df)
                .mark_line(clip=True, filled=True, fillOpacity=0.14, strokeDash=[4, 3], strokeWidth=1.0)
                .encode(
                    x=x_enc,
                    y=y_enc,
                    detail=alt.Detail("bin:N"),
                    order=alt.Order("pt:Q"),
                )
            )

    # 3. Data points (with `_row_id` for brush selection in NEO Results UI).
    if rad.size > 0:
        px, py = _polar_to_xy(plot_rad, radii)
        pts_df = pl.DataFrame(
            {
                "x": px,
                "y": py,
                "value": orig,
                "_row_id": rids,
            }
        )
        layers.append(
            alt.Chart(pts_df)
            .mark_circle(clip=True, size=34, opacity=0.85)
            .encode(
                x=x_enc,
                y=y_enc,
                tooltip=[
                    alt.Tooltip("value:Q", title=var_label, format=".3f"),
                    alt.Tooltip("_row_id:Q", title="Row", format="d"),
                ],
            )
        )

    # 4. Optional mean resultant vector (shaft + closed triangular arrowhead).
    if show_mean_vector and math.isfinite(mean_rad) and math.isfinite(mean_length) and mean_length > 1e-6:
        tip_r = min(mean_length, 1.0) * 0.95
        head_len = min(max(0.08, mean_length * 0.14), tip_r * 0.45)
        head_w = head_len * 0.48
        ux, uy = math.sin(mean_rad), math.cos(mean_rad)
        nx, ny = math.cos(mean_rad), -math.sin(mean_rad)
        shaft_end_r = max(0.0, tip_r - 0.75 * head_len)

        shaft_df = pl.DataFrame(
            {
                "x": [0.0, shaft_end_r * ux],
                "y": [0.0, shaft_end_r * uy],
                "pt": [0, 1],
            }
        )
        layers.append(
            alt.Chart(shaft_df)
            .mark_line(clip=True, strokeWidth=2.5)
            .encode(x=x_enc, y=y_enc, order=alt.Order("pt:Q"))
        )

        base_x = (tip_r - head_len) * ux
        base_y = (tip_r - head_len) * uy
        head_df = pl.DataFrame(
            {
                "x": [tip_r * ux, base_x + head_w * nx, base_x - head_w * nx, tip_r * ux],
                "y": [tip_r * uy, base_y + head_w * ny, base_y - head_w * ny, tip_r * uy],
                "pt": [0, 1, 2, 3],
            }
        )
        layers.append(
            alt.Chart(head_df)
            .mark_line(clip=True, filled=True, fillOpacity=1.0, strokeWidth=0.5)
            .encode(x=x_enc, y=y_enc, order=alt.Order("pt:Q"))
        )

    # 5. Cardinal compass labels around the perimeter (`0`, `P/4`, `P/2`, `3P/4`).
    label_rows = [
        {"x": 0.0, "y": label_r, "label": _format_period_tick(0.0)},
        {"x": label_r, "y": 0.0, "label": _format_period_tick(period / 4.0)},
        {"x": 0.0, "y": -label_r, "label": _format_period_tick(period / 2.0)},
        {"x": -label_r, "y": 0.0, "label": _format_period_tick(3.0 * period / 4.0)},
    ]
    labels_df = pl.DataFrame(label_rows)
    layers.append(
        alt.Chart(labels_df)
        .mark_text(clip=True, fontSize=12, fontWeight="bold", align="center", baseline="middle")
        .encode(x=x_enc, y=y_enc, text="label:N")
    )

    return (
        alt.layer(*layers)
        .properties(width=size, height=size)
        .configure_view(strokeWidth=0)
    )
