"""Regression tests for extreme/degenerate numeric inputs in `jasp_circular`."""

from __future__ import annotations

import math
from pathlib import Path

import polars as pl

import jasp.testing as jt
import jasp_circular as jc
from jasp_circular.stats import a1inv


def test_a1inv_near_one_no_zero_division() -> None:
    """`a1inv(x)` must not raise ZeroDivisionError when `x` is 1 ULP below 1.0."""
    near_one = math.nextafter(1.0, 0.0)
    val = a1inv(near_one)
    assert val > 0.0
    assert a1inv(1.0) == float("inf")
    # Check accuracy away from 1.0 remains identical to Fisher (1993) cubic inverse
    x = 0.92
    assert math.isclose(a1inv(x), 1.0 / (x**3 - 4.0 * x**2 + 3.0 * x), rel_tol=1e-14)


def test_circular_descriptives_constant_and_singleton_splits(tmp_path: Path) -> None:
    """Constant columns and 1-row splits (`rbar` ~ 1.0 - eps) must not raise ZeroDivisionError."""
    n = 30
    df = pl.DataFrame(
        {
            "const_col": [12.3] * n,
            "angles": [float(i) * 0.2 for i in range(n)],
            "singleton_grp": [f"lvl_{i}" for i in range(n)],
        }
    )
    ds = jt.make_dataset(df, tmp_path / "circ.arrow", column_types={"singleton_grp": "nominal"})

    out_const = jt.run_analysis(
        jc.MODULE.analyses["CircularStatisticsDescriptives"],
        ds,
        {"variables": ["const_col"], "variance": True},
    )
    jt.assert_valid_document(out_const.document)

    out_split = jt.run_analysis(
        jc.MODULE.analyses["CircularStatisticsDescriptives"],
        ds,
        {"variables": ["angles"], "split_variable": "singleton_grp", "variance": True},
    )
    jt.assert_valid_document(out_split.document)
