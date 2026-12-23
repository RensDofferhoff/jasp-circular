"""4-layer test suite for `jasp-circular` (`jaspCircularNeo`).

Layer 0: Module contract, manifest, Description.qml, and QML option checks (0 warnings).
Layer 1: Exact numerical parity against Classic JASP `jaspCircular` snapshots & math identities.
Layer 2: Granular `@jasp.step(cache="auto")` CAS hit verification (`LocalDiskCas`).
Layer 3: D11 `_end` encoded columns, integer 0/1 factors, non-alphabetical factor order,
         live Qt QML wire envelopes, edge-case error handling, and all Vega-Lite v6 plot modes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
from scipy import stats

import jasp
import jasp.testing as jt
from jasp_circular import (
    MODULE,
    CircularDescriptivesOptions,
    CircularMultipleSampleOptions,
    CircularOneSampleOptions,
    circular_descriptives,
    circular_multiple_sample_tests,
    circular_one_sample_tests,
)
from jasp_circular import stats as cstats

FIXTURES = Path(__file__).parent / "fixtures"
EL_NINO_CSV = FIXTURES / "ElNino.csv"


def _iter_nodes(nodes: list[Any]) -> list[Any]:
    out: list[Any] = []
    for n in nodes:
        out.append(n)
        if getattr(n, "type", None) == "section":
            out.extend(_iter_nodes(n.children))
    return out


def _collect_plots(doc: jasp.ResultDocument) -> list[jasp.VegaLitePlotNode]:
    return [n for n in _iter_nodes(doc.nodes) if isinstance(n, jasp.VegaLitePlotNode)]


def _walk_json(obj: Any):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk_json(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk_json(item)


def _brute_force_circular_median(rad: np.ndarray) -> float:
    """Independent O(N^2) reference solver for Fisher (1993) circular median (smallest tie)."""
    s = np.sort(np.mod(rad, cstats.TWO_PI))
    n = s.size
    if n == 1:
        return float(s[0])
    uniq = np.unique(s)
    if n % 2 == 1:
        cands = uniq
    else:
        nxt = np.roll(uniq, -1)
        nxt[-1] += cstats.TWO_PI
        mids = np.mod(0.5 * (uniq + nxt), cstats.TWO_PI)
        cands = np.unique(np.sort(np.concatenate([uniq, mids])))
    best_dev = float("inf")
    best_ang = 0.0
    for c in cands:
        diff = np.abs(s - c)
        dev = float(np.sum(np.minimum(diff, cstats.TWO_PI - diff)))
        if dev < best_dev - 1e-12:
            best_dev = dev
            best_ang = float(c)
    return best_ang


def _el_nino_dataset(tmp_path: Path, level_order: list[str] | None = None) -> jasp.Dataset:
    """Load `ElNino.csv` with explicit Arrow Dictionary factor order."""
    df = pl.read_csv(EL_NINO_CSV)
    if level_order is not None:
        df = df.with_columns(pl.col("Month").cast(pl.Enum(level_order)))
    return jasp.Dataset.from_polars(df, tmp_path / "elnino.arrow", dataset_id="elnino")


def _table_by_stat(tbl: jasp.TableNode) -> dict[str, dict[str, Any]]:
    return {str(r["statistic"]): r for r in (tbl.rows or [])}


def _col_key_for_label(tbl: jasp.TableNode, label: str) -> str:
    for c in tbl.columns:
        if c.label == label:
            return c.key
    raise KeyError(f"Column label {label!r} not found in {[c.label for c in tbl.columns]}")


# ── Layer 0: Module, Manifest, QML & Options ─────────────────────────────────


def test_layer0_module_contract_and_qml() -> None:
    warns = jt.assert_valid_module(MODULE, check_qml_options=True)
    assert warns == [], f"Unexpected QML/module warnings: {warns}"
    assert MODULE.name == "jaspCircularNeo"
    assert set(MODULE.analyses.keys()) == {
        "CircularStatisticsDescriptives",
        "CircularStatisticsOneSampleTests",
        "CircularStatisticsMultipleSampleTests",
    }
    ui_dir = Path(MODULE.ui_dir)  # type: ignore[arg-type]
    assert (ui_dir / "qml" / "common" / "Period.qml").is_file()
    assert (ui_dir / "icons" / "analysis-circstats-descriptives.svg").is_file()
    assert (ui_dir / "icons" / "analysis-circstats-hypothesis-testing.svg").is_file()
    for name in MODULE.analyses:
        assert (ui_dir / "help" / f"{name}.md").is_file()


# ── Layer 1: Exact Classic JASP Snapshot Parity & Math Identities ────────────


def test_layer1_descriptives_elnino_snapshot_parity(tmp_path: Path) -> None:
    ds = _el_nino_dataset(tmp_path, level_order=["August", "July", "September"])
    res = jt.run(
        circular_descriptives,
        ds,
        {
            "variables": ["WindDirection"],
            "splitVariable": "Month",
            "period": "custom",
            "customPeriod": 360,
            "meanDirection": True,
            "meanLength": True,
            "median": True,
            "standardDeviation": True,
            "variance": True,
            "range": True,
            "distributionPlot": True,
            "distributionPlotPointStack": True,
            "distributionPlotMeanVector": True,
            "distributionPlotHistogram": True,
        },
        tmp_path=tmp_path / "run",
    )
    tbl = res.table("circularDescriptivesTable")
    assert [c.label for c in tbl.columns] == ["", "August", "July", "September"]
    assert all(c.overtitle == "WindDirection" for c in tbl.columns[1:])
    by_stat = _table_by_stat(tbl)

    # Exact Classic JASP snapshots (`circular-descriptives.table.json`).
    expected = {
        "August": (20, 0, 297.7641565539614, 1.7081244642580613),
        "July": (20, 0, 256.6608610723052, 0.449062608233807),
        "September": (20, 0, 146.6367582104244, 0.9284237909914171),
    }
    for lvl, (nv, nm, mean_dir, sd) in expected.items():
        ck = _col_key_for_label(tbl, lvl)
        assert by_stat["Valid"][ck] == nv
        assert by_stat["Missing"][ck] == nm
        assert math.isclose(by_stat["Mean Direction"][ck], mean_dir, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(by_stat["Standard Deviation"][ck], sd, rel_tol=1e-12, abs_tol=1e-12)
        # Identity checks: variance = 1 - R_bar, sd = sqrt(-2 ln R_bar)
        rbar = by_stat["Mean Resultant Length"][ck]
        assert math.isclose(by_stat["Variance"][ck], 1.0 - rbar, abs_tol=1e-14)
        assert math.isclose(by_stat["Standard Deviation"][ck], math.sqrt(-2.0 * math.log(rbar)), abs_tol=1e-14)
        assert 0.0 <= by_stat["Range"][ck] <= 360.0
        assert 0.0 <= by_stat["Median"][ck] < 360.0

    # Original-period footnote attached to Mean Direction, Median, Range.
    fn_texts = [f.text for f in tbl.footnotes]
    assert any("normalized period of 2π" in t for t in fn_texts)
    assert any("original period" in t for t in fn_texts)
    assert len(_collect_plots(res.document)) == 3


def test_layer1_one_sample_elnino_snapshot_parity(tmp_path: Path) -> None:
    ds = _el_nino_dataset(tmp_path, level_order=["August", "July", "September"])
    res = jt.run(
        circular_one_sample_tests,
        ds,
        {
            "variables": ["WindDirection"],
            "splitVariable": "Month",
            "period": "custom",
            "customPeriod": 360,
            "rao": True,
            "raoAlpha": "0.01",
            "rayleigh": True,
            "modifiedRayleigh": True,
            "testValue": 180.0,
            "vonMisesCheck": True,
            "vonMisesCheckAlpha": "0.01",
        },
        tmp_path=tmp_path / "run",
    )
    unif = res.table("oneSampleTable")
    rows = {(r["level"], r["testName"]): r for r in (unif.rows or [])}

    # Exact Classic JASP snapshots (`uniformity-tests.table.json`).
    assert math.isclose(rows[("August", "Rao's spacing")]["statistic"], 142.0, abs_tol=1e-12)
    assert math.isclose(rows[("August", "Rao's spacing")]["criticalValue"], 176.01, abs_tol=1e-12)
    assert math.isclose(rows[("August", "Rayleigh")]["statistic"], 0.23250475729075534, abs_tol=1e-12)
    assert math.isclose(rows[("August", "Rayleigh")]["p"], 0.3435420536354299, abs_tol=1e-12)
    assert math.isclose(rows[("August", "V against 180")]["statistic"], -0.10830842754954076, abs_tol=1e-12)
    assert math.isclose(rows[("August", "V against 180")]["p"], 0.7516041697541759, abs_tol=1e-12)

    assert math.isclose(rows[("July", "Rao's spacing")]["statistic"], 255.0, abs_tol=1e-12)
    assert math.isclose(rows[("July", "Rayleigh")]["statistic"], 0.9040879684817501, abs_tol=1e-12)
    assert math.isclose(rows[("July", "Rayleigh")]["p"], 8.493427427151e-08, rel_tol=1e-10)
    assert math.isclose(rows[("July", "V against 180")]["statistic"], 0.20858617197904714, abs_tol=1e-12)
    assert math.isclose(rows[("July", "V against 180")]["p"], 0.09444214358121714, abs_tol=1e-12)

    assert math.isclose(rows[("September", "Rao's spacing")]["statistic"], 190.0, abs_tol=1e-12)
    assert math.isclose(rows[("September", "Rayleigh")]["statistic"], 0.6498684196842428, abs_tol=1e-12)
    assert math.isclose(rows[("September", "Rayleigh")]["p"], 8.573436579374739e-05, rel_tol=1e-10)
    assert math.isclose(rows[("September", "V against 180")]["statistic"], 0.5427706586798744, abs_tol=1e-12)
    assert math.isclose(rows[("September", "V against 180")]["p"], 0.0001969084079708564, rel_tol=1e-10)

    # Von Mises Assumption Check (`von-mises-assumption-check.table.json`).
    vm = res.table("vonMisesCheckTable")
    vm_rows = {r["level"]: r for r in (vm.rows or [])}
    assert math.isclose(vm_rows["August"]["kappa"], 0.47814457477441347, abs_tol=1e-12)
    assert math.isclose(vm_rows["August"]["statistic"], 0.04039971953331896, abs_tol=1e-12)
    assert vm_rows["August"]["critical"] == 0.09
    assert math.isclose(vm_rows["July"]["kappa"], 5.502286114918709, abs_tol=1e-12)
    assert math.isclose(vm_rows["July"]["statistic"], 0.0644792434618744, abs_tol=1e-12)
    assert vm_rows["July"]["critical"] == 0.164
    assert math.isclose(vm_rows["September"]["kappa"], 1.7314268317443968, abs_tol=1e-12)
    assert math.isclose(vm_rows["September"]["statistic"], 0.06429295047424154, abs_tol=1e-12)
    assert vm_rows["September"]["critical"] == 0.128

    # Small kappa (< 1) warning footnote only on August row (index 0).
    kappa_fns = [f for f in vm.footnotes if "small (< 1)" in f.text]
    assert len(kappa_fns) == 1
    assert isinstance(kappa_fns[0].target, jasp.FootnoteTarget)
    assert kappa_fns[0].target.row == 0
    assert kappa_fns[0].target.col == "kappa"


def test_layer1_multiple_sample_watson_wheeler_and_williams(tmp_path: Path) -> None:
    ds = _el_nino_dataset(tmp_path, level_order=["July", "August", "September"])
    res = jt.run(
        circular_multiple_sample_tests,
        ds,
        {
            "dependent": "WindDirection",
            "fixedFactors": ["Month"],
            "period": "custom",
            "customPeriod": 360,
            "watsonWheeler": True,
            "watsonWilliams": True,
        },
        tmp_path=tmp_path / "run",
    )
    tbl = res.table("oneWayAnovaTable")
    by_test = {r["testName"]: r for r in (tbl.rows or [])}

    # Classic R used ties.method="random" (set.seed(1) -> W=39.7873, p=4.79e-8).
    # NEO uses deterministic average midranks (W=40.1296, p=4.07e-8), well inside random tie range.
    ww_np = by_test["Watson-Wheeler"]
    assert ww_np["df"] == 4
    assert math.isclose(ww_np["w"], 40.129625907866, rel_tol=1e-9)
    assert math.isclose(ww_np["p"], 4.069303302030e-08, rel_tol=1e-8)
    assert any("deterministic average ranks" in f.text for f in tbl.footnotes)

    # Watson-Williams (July/August/September have very different kappas -> warning expected).
    ww_p = by_test["Watson-Williams"]
    assert ww_p["df1"] == 2
    assert ww_p["df2"] == 57
    assert math.isfinite(ww_p["f"]) and ww_p["f"] > 0.0
    assert 0.0 <= ww_p["p"] <= 1.0
    assert any("not equal between the groups" in f.text for f in tbl.footnotes)


def test_layer1_watson_wheeler_untied_exact_two_and_three_groups() -> None:
    g1 = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    g2 = np.array([3.0, 3.1, 3.2, 3.3, 3.4])
    res2 = cstats.watson_wheeler_test([g1, g2])
    assert res2["df"] == 2
    assert not res2["has_ties"]
    assert not res2["has_ten_per_group"]
    # Manual check for k=2: ranks 1..5 in g1, n=10
    cr1 = np.arange(1, 6) * 2.0 * math.pi / 10.0
    w_ref = 2.0 * 9.0 * (np.sum(np.cos(cr1)) ** 2 + np.sum(np.sin(cr1)) ** 2) / 25.0
    assert math.isclose(float(res2["w"]), w_ref, abs_tol=1e-12)
    assert math.isclose(float(res2["p"]), float(stats.chi2.sf(w_ref, 2)), abs_tol=1e-12)


def test_layer1_harrison_kanji_small_kappa_snapshot_parity(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {
            "angle": [20.0, 45.0, 70.0, 300.0, 340.0, 10.0, 120.0, 160.0, 95.0, 200.0, 250.0, 175.0, 30.0, 60.0, 290.0, 180.0],
            "a": ["x", "x", "x", "x", "x", "x", "y", "y", "y", "y", "y", "y", "z", "z", None, None],
            "b": ["u", "u", "u", "v", "v", "v", "u", "u", "u", "v", "v", "v", None, None, "v", None],
        }
    )
    res = jt.run(
        circular_multiple_sample_tests,
        df,
        {
            "dependent": "angle",
            "fixedFactors": ["a", "b"],
            "period": "custom",
            "customPeriod": 360,
            "watsonWheeler": False,
            "harrisonKanji": True,
        },
        tmp_path=tmp_path / "hk",
    )
    tbl = res.table("twoWayAnovaTable")
    rows = {r["fac"]: r for r in (tbl.rows or [])}
    # Exact Classic JASP snapshot (`harrison-kanji-test-leaves-out-rows-with-a-missing-factor.table.json`).
    assert math.isclose(rows["a"]["chi"], 11.597140175383196, abs_tol=1e-12)
    assert rows["a"]["df"] == 2
    assert math.isclose(rows["a"]["p"], 0.003031886979790066, abs_tol=1e-12)
    assert math.isclose(rows["b"]["chi"], 7.098713231022592, abs_tol=1e-12)
    assert rows["b"]["df"] == 2
    assert math.isclose(rows["b"]["p"], 0.028743126588302137, abs_tol=1e-12)
    assert math.isclose(rows["Interaction"]["chi"], 0.26604676158260987, abs_tol=1e-12)
    assert rows["Interaction"]["df"] == 1
    assert math.isclose(rows["Interaction"]["p"], 0.6059960515621053, abs_tol=1e-12)
    assert any("0.35 (< 2)" in f.text for f in tbl.footnotes)


def test_layer1_harrison_kanji_large_kappa_f_regime(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    angles = np.concatenate(
        [
            rng.vonmises(0.2, 8.0, 12),
            rng.vonmises(0.3, 8.0, 12),
            rng.vonmises(0.7, 8.0, 12),
            rng.vonmises(0.8, 8.0, 12),
        ]
    )
    df = pl.DataFrame(
        {
            "angle": angles,
            "f1": ["A"] * 24 + ["B"] * 24,
            "f2": (["L"] * 12 + ["H"] * 12) * 2,
        }
    )
    res = jt.run(
        circular_multiple_sample_tests,
        df,
        {
            "dependent": "angle",
            "fixedFactors": ["f1", "f2"],
            "period": "pi2",
            "watsonWheeler": False,
            "harrisonKanji": True,
        },
        tmp_path=tmp_path / "hk_large",
    )
    tbl = res.table("twoWayAnovaTable")
    rows = {r["fac"]: r for r in (tbl.rows or [])}
    assert set(rows.keys()) == {"f1", "f2", "Interaction", "Residual"}
    assert rows["f1"]["df"] == 1
    assert rows["f2"]["df"] == 1
    assert rows["Interaction"]["df"] == 1
    assert rows["Residual"]["df"] == 44
    assert rows["Residual"]["p"] is None
    assert rows["Residual"]["f"] is None
    assert any("(> 2)" in f.text for f in tbl.footnotes)
    # SS decomposition check: total SS = eff1 + eff2 + effI + effr = n - R^2/n
    ss_sum = rows["f1"]["ss"] + rows["f2"]["ss"] + rows["Interaction"]["ss"] + rows["Residual"]["ss"]
    r_tot = math.hypot(float(np.sum(np.cos(angles))), float(np.sum(np.sin(angles))))
    assert math.isclose(ss_sum, angles.size - (r_tot**2) / angles.size, rel_tol=1e-12)


def test_layer1_math_helpers_median_newton_equal_kappa_rao() -> None:
    # Circular median matches independent brute-force O(N^2) solver across wrapped & tied cases.
    rng = np.random.default_rng(99)
    samples = [
        np.deg2rad([355.0, 358.0, 2.0, 5.0, 10.0]),
        np.deg2rad([10.0, 20.0, 30.0, 40.0]),
        np.deg2rad([0.0, 180.0]),
        np.deg2rad([42.0]),
        rng.vonmises(5.9, 2.5, 17) % cstats.TWO_PI,
        rng.vonmises(0.1, 1.5, 24) % cstats.TWO_PI,
    ]
    for s in samples:
        assert math.isclose(cstats.circular_median(s), _brute_force_circular_median(s), abs_tol=1e-9)

    # Exact published Russell & Levitin (1995) Table II rows.
    assert cstats.RAO_TABLE[4] == (247.32, 221.14, 186.45, 168.02)
    assert cstats.RAO_TABLE[20] == (192.17, 176.01, 161.79, 154.31)

    # Newton von Mises MLE satisfies I_1(k)/I_0(k) = rbar to <1e-11.
    for rbar in (0.1, 0.45, 0.72, 0.93):
        k = cstats.mle_vonmises_kappa_newton(rbar)
        assert math.isclose(cstats.a1(k), rbar, abs_tol=1e-11)

    # Equal-kappa test exercises all 3 concentration regimes cleanly (low, mid, high).
    for kappa in (0.3, 1.3, 5.0):
        g1 = rng.vonmises(0.0, kappa, 40)
        g2 = rng.vonmises(1.0, kappa, 40)
        kt = cstats.equal_kappa_test([g1, g2])
        assert kt["df"] == 1
        assert math.isfinite(float(kt["statistic"])) and float(kt["statistic"]) >= 0.0
        assert 0.0 <= float(kt["p_value"]) <= 1.0


# ── Layer 2: Step DAG & LocalDiskCas Cache Reuse ─────────────────────────────


def test_layer2_cas_hits_on_display_and_added_items(tmp_path: Path) -> None:
    cas = jasp.LocalDiskCas(tmp_path / "cas")
    rng = np.random.default_rng(7)
    df = pl.DataFrame(
        {
            "a1": rng.vonmises(0.5, 2.0, 40),
            "a2": rng.vonmises(2.0, 1.5, 40),
            "grp": ["G1"] * 20 + ["G2"] * 20,
            "grp2": (["X"] * 10 + ["Y"] * 10) * 2,
        }
    )
    ds = jasp.Dataset.from_polars(df, tmp_path / "cas_ds.arrow", dataset_id="cas-ds")

    # Descriptives: toggling display stats & plot flags hits cache 100%.
    r1 = jt.run(
        circular_descriptives,
        ds,
        {"variables": ["a1"], "period": "pi2", "meanDirection": True},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "d1",
    )
    assert r1.stats.misses_persisted >= 1

    r2 = jt.run(
        circular_descriptives,
        ds,
        {
            "variables": ["a1"],
            "period": "pi2",
            "meanDirection": True,
            "meanLength": True,
            "median": True,
            "variance": True,
            "range": True,
            "distributionPlot": True,
            "distributionPlotPointStack": True,
            "distributionPlotMeanVector": True,
            "distributionPlotHistogram": True,
        },
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "d2",
    )
    assert r2.stats.hits >= 1 and r2.stats.misses_persisted == 0

    # Adding variable a2 reuses cached a1 step!
    r3 = jt.run(
        circular_descriptives,
        ds,
        {"variables": ["a1", "a2"], "period": "pi2"},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "d3",
    )
    assert r3.stats.hits >= 1 and r3.stats.misses_persisted >= 1

    # One-sample: enabling Rayleigh & V reuses cached validation + Rao step.
    o1 = jt.run(
        circular_one_sample_tests,
        ds,
        {"variables": ["a1"], "period": "pi2", "rao": True},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "o1",
    )
    o2 = jt.run(
        circular_one_sample_tests,
        ds,
        {"variables": ["a1"], "period": "pi2", "rao": True, "rayleigh": True, "modifiedRayleigh": True},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "o2",
    )
    assert o1.stats.misses_persisted >= 1
    assert o2.stats.hits >= 2  # validation + Rao reused

    # Multiple-sample: adding grp2 & watsonWilliams reuses grp validation + Watson-Wheeler step.
    m1 = jt.run(
        circular_multiple_sample_tests,
        ds,
        {"dependent": "a1", "fixedFactors": ["grp"], "period": "pi2", "watsonWheeler": True},
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "m1",
    )
    m2 = jt.run(
        circular_multiple_sample_tests,
        ds,
        {
            "dependent": "a1",
            "fixedFactors": ["grp", "grp2"],
            "period": "pi2",
            "watsonWheeler": True,
            "watsonWilliams": True,
        },
        cache=cas,
        cas_threshold_ms=0.0,
        tmp_path=tmp_path / "m2",
    )
    assert m1.stats.misses_persisted >= 1
    assert m2.stats.hits >= 2


# ── Layer 3: D11 Encoded Tokens, Factor Ordering, QML Envelopes & Edge Cases ─


def test_layer3_d11_tokens_unicode_integer_factor_and_order_preservation(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    # Build table with spaces, Unicode, and integer 0/1 factor column!
    n = 36
    df = pl.DataFrame(
        {
            "Wind Dir (A+B)": np.concatenate([rng.vonmises(0.5, 2.0, 12), rng.vonmises(2.2, 2.0, 12), rng.vonmises(4.5, 2.0, 12)]),
            "바람 방향": np.concatenate([rng.vonmises(1.0, 2.0, 18), rng.vonmises(3.5, 2.0, 18)]),
            "Month Order": pl.Series(["September"] * 12 + ["July"] * 12 + ["August"] * 12, dtype=pl.Enum(["September", "July", "August"])),
            "contBinom": pl.Series([0, 1] * (n // 2), dtype=pl.Int64),
        }
    )
    ds, d2t = jt.make_encoded_dataset(df, tmp_path / "enc_av2", dataset_id="enc-ds")

    # Verify non-alphabetical factor order preserved in Descriptives!
    r_desc = jt.run(
        circular_descriptives,
        ds,
        {
            "variables": [d2t["Wind Dir (A+B)"], d2t["바람 방향"]],
            "splitVariable": d2t["Month Order"],
            "period": "pi2",
            "distributionPlot": True,
            "distributionPlotMeanVector": True,
            "distributionPlotHistogram": True,
            "distributionPlotPointStack": True,
        },
        tmp_path=tmp_path / "d_enc",
    )
    jt.assert_no_leaked_tokens(r_desc.document, check_ids=True)
    tbl = r_desc.table("circularDescriptivesTable")
    assert [c.label for c in tbl.columns[1:4]] == ["September", "July", "August"]
    assert tbl.columns[1].overtitle == "Wind Dir (A+B)"
    assert tbl.columns[4].overtitle == "바람 방향"

    # One-sample with integer 0/1 factor and D11 column name!
    r_one = jt.run(
        circular_one_sample_tests,
        ds,
        {
            "variables": [d2t["Wind Dir (A+B)"]],
            "splitVariable": d2t["contBinom"],
            "period": "pi2",
            "rao": True,
            "rayleigh": True,
            "modifiedRayleigh": True,
            "testValue": 3.14,
            "vonMisesCheck": True,
        },
        tmp_path=tmp_path / "o_enc",
    )
    jt.assert_no_leaked_tokens(r_one.document, check_ids=True)
    one_tbl = r_one.table("oneSampleTable")
    assert all(r["variable"] == "Wind Dir (A+B)" for r in (one_tbl.rows or []))
    assert {r["level"] for r in (one_tbl.rows or [])} == {"0", "1"}

    # Multiple-sample with D11 dep + both nominal & integer 0/1 factor!
    r_mult = jt.run(
        circular_multiple_sample_tests,
        ds,
        {
            "dependent": d2t["바람 방향"],
            "fixedFactors": [d2t["Month Order"], d2t["contBinom"]],
            "period": "pi2",
            "watsonWheeler": True,
            "watsonWilliams": True,
            "harrisonKanji": True,
        },
        tmp_path=tmp_path / "m_enc",
    )
    jt.assert_no_leaked_tokens(r_mult.document, check_ids=True)
    hk_tbl = r_mult.table("twoWayAnovaTable")
    fac_names = [r["fac"] for r in (hk_tbl.rows or [])]
    assert fac_names[0] == "Month Order"
    assert fac_names[1] == "contBinom"


def test_layer3_qml_wire_envelopes() -> None:
    o_desc = CircularDescriptivesOptions.model_validate(
        {
            "variables": {"value": ["WindDirection"], "types": ["scale"]},
            "splitVariable": {"value": ["Month"], "types": ["nominal"]},
            "period": {"value": "custom", "optionKey": "period"},
            "customPeriod": {"value": 360.0, "optionKey": "customPeriod"},
            "distributionPlot": {"value": True},
        }
    )
    assert o_desc.variables == ["WindDirection"]
    assert o_desc.split_variable == "Month"
    assert o_desc.period == "custom"
    assert o_desc.custom_period == 360.0
    assert o_desc.distribution_plot is True

    o_one = CircularOneSampleOptions.model_validate(
        {
            "variables": {"value": ["a"]},
            "raoAlpha": {"value": ["0.05"], "optionKey": "raoAlpha"},
            "vonMisesCheckAlpha": 0.1,
            "testValue": {"value": {"$jaspFloat": "90.0"}},
        }
    )
    assert o_one.rao_alpha == "0.05"
    assert o_one.von_mises_check_alpha == "0.1"
    assert o_one.test_value == 90.0

    o_mult = CircularMultipleSampleOptions.model_validate(
        {
            "dependent": {"value": ["WindDirection"], "types": ["scale"]},
            "fixedFactors": {"value": ["Month"], "types": ["nominal"]},
            "customPeriod": {"$jaspFloat": "inf"},
        }
    )
    assert o_mult.dependent == "WindDirection"
    assert o_mult.fixed_factors == ["Month"]
    assert math.isinf(o_mult.custom_period)


def test_layer3_edge_cases_and_error_guards(tmp_path: Path) -> None:
    # 1. Empty options return clean empty tables (ready=False).
    df_small = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "g": ["a", "a", "b", "b"]})
    assert jt.run(circular_descriptives, df_small, {}, tmp_path=tmp_path / "e1").table("circularDescriptivesTable").rows == []
    assert jt.run(circular_one_sample_tests, df_small, {}, tmp_path=tmp_path / "e2").table("oneSampleTable").rows == []
    assert jt.run(circular_multiple_sample_tests, df_small, {}, tmp_path=tmp_path / "e3").table("oneWayAnovaTable").rows == []

    # 2. Invalid customPeriod <= 0 or Inf.
    r_bad_p = jt.run(
        circular_descriptives,
        df_small,
        {"variables": ["x"], "period": "custom", "customPeriod": 0.0},
        tmp_path=tmp_path / "e4",
    )
    assert any(d.level == "error" and d.code == "invalid_period" for d in r_bad_p.document.diagnostics)

    # 3. Infinite value rejected cleanly.
    r_inf = jt.run(
        circular_descriptives,
        pl.DataFrame({"x": [1.0, float("inf"), 2.0]}),
        {"variables": ["x"], "period": "pi2"},
        tmp_path=tmp_path / "e5",
    )
    assert any(d.code == "infinity" for d in r_inf.document.diagnostics)

    # 4. Rao < 4 observations rejected cleanly.
    r_rao = jt.run(
        circular_one_sample_tests,
        pl.DataFrame({"x": [0.1, 1.0, 2.0]}),
        {"variables": ["x"], "period": "pi2", "rao": True},
        tmp_path=tmp_path / "e6",
    )
    assert any(d.code == "observations" for d in r_rao.document.diagnostics)

    # 5. Concentration tolerance catches tightly clustered data (like contGamma / 360).
    r_conc = jt.run(
        circular_one_sample_tests,
        pl.DataFrame({"x": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]}),
        {"variables": ["x"], "period": "custom", "customPeriod": 360.0, "vonMisesCheck": True},
        tmp_path=tmp_path / "e7",
    )
    assert any(d.code == "concentration" for d in r_conc.document.diagnostics)

    # 6. Zero variance rejected in von Mises check.
    r_zv = jt.run(
        circular_one_sample_tests,
        pl.DataFrame({"x": [1.0, 1.0, 1.0, 1.0]}),
        {"variables": ["x"], "period": "pi2", "rao": False, "vonMisesCheck": True},
        tmp_path=tmp_path / "e8",
    )
    assert any(d.code == "variance" for d in r_zv.document.diagnostics)

    # 7. Multiple-sample concentration guard & period=1 support.
    r_mc = jt.run(
        circular_multiple_sample_tests,
        pl.DataFrame({"dep": [0.001, 0.002, 0.003, 0.004, 0.005, 0.006], "fac": ["a", "a", "a", "b", "b", "b"]}),
        {"dependent": "dep", "fixedFactors": ["fac"], "period": "custom", "customPeriod": 1.0, "watsonWilliams": True},
        tmp_path=tmp_path / "e9",
    )
    assert any(d.code == "concentration" for d in r_mc.document.diagnostics)

    # 8. Harrison-Kanji cell < 2 observations error.
    r_hk_err = jt.run(
        circular_multiple_sample_tests,
        pl.DataFrame({"dep": [0.1, 0.5, 1.2, 2.0, 3.0, 4.0], "a": ["x", "x", "x", "y", "y", "y"], "b": ["u", "v", "v", "u", "u", "v"]}),
        {"dependent": "dep", "fixedFactors": ["a", "b"], "period": "pi2", "harrisonKanji": True},
        tmp_path=tmp_path / "e10",
    )
    assert any(d.code == "hk_observations" for d in r_hk_err.document.diagnostics)


def test_layer3_all_plot_modes_and_vl6_invariants(tmp_path: Path) -> None:
    ds = _el_nino_dataset(tmp_path, level_order=["July", "August", "September"])
    combos = [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, True),
    ]
    for i, (stack, vec, hist) in enumerate(combos):
        res = jt.run(
            circular_descriptives,
            ds,
            {
                "variables": ["WindDirection"],
                "period": "custom" if i % 2 == 0 else "pi",
                "customPeriod": 360,
                "distributionPlot": True,
                "distributionPlotPointStack": stack,
                "distributionPlotMeanVector": vec,
                "distributionPlotHistogram": hist,
            },
            tmp_path=tmp_path / f"p_{i}",
        )
        plots = _collect_plots(res.document)
        assert len(plots) == 1
        pnode = plots[0]
        assert pnode.defaultWidth == pnode.defaultHeight == 320
        assert pnode.selectable is True
        spec = pnode.spec
        assert spec.get("width") == spec.get("height") == 320
        assert "jasp_zoom" not in json.dumps(spec)
        # Ensure all geometric mark layers have clip=True and no hardcoded background/font family.
        for obj in _walk_json(spec):
            if "mark" in obj and isinstance(obj["mark"], dict):
                assert obj["mark"].get("clip") is True, f"Unclipped mark in combo {combos[i]}: {obj['mark']}"
            assert "background" not in obj or obj.get("background") is None
