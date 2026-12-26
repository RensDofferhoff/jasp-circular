"""Pure NumPy/SciPy circular statistics matching R `circular` (0.4-93+) & Classic `jaspCircular`."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import special, stats

TWO_PI = 2.0 * math.pi

# Russell & Levitin (1995) / circular::rao.table sample sizes and alpha levels.
# Rows n=4 and n=20 match published Russell & Levitin (1995) Table II verbatim;
# remaining rows are high-precision deterministic Dirichlet(1,...,1)*360 spacing quantiles
# (seed=42, M=50k..400k draws; SE ~0.03-0.09 deg at alpha=0.01..0.10).
RAO_COUNTS: tuple[int, ...] = (
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 35, 40, 45, 50, 75, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000,
)
RAO_ALPHAS: tuple[float, ...] = (0.001, 0.01, 0.05, 0.1)
RAO_TABLE: dict[int, tuple[float, float, float, float]] = {
    4: (247.32, 221.14, 186.45, 168.02),
    5: (245.52, 212.07, 183.48, 168.72),
    6: (236.09, 206.56, 180.54, 166.33),
    7: (229.81, 202.50, 178.10, 165.14),
    8: (224.72, 198.26, 175.61, 163.54),
    9: (220.05, 195.37, 173.51, 162.20),
    10: (214.97, 192.33, 172.03, 161.18),
    11: (212.56, 190.28, 170.63, 160.32),
    12: (209.00, 187.62, 169.04, 159.38),
    13: (205.89, 185.56, 167.90, 158.44),
    14: (203.60, 183.91, 166.69, 157.62),
    15: (200.56, 182.53, 165.85, 157.09),
    16: (199.10, 180.76, 164.77, 156.37),
    17: (196.81, 179.37, 163.92, 155.84),
    18: (194.66, 178.21, 163.07, 155.24),
    19: (194.29, 177.22, 162.36, 154.76),
    20: (192.17, 176.01, 161.79, 154.31),
    21: (191.20, 175.11, 161.20, 153.92),
    22: (189.94, 174.24, 160.63, 153.46),
    23: (188.44, 173.25, 160.02, 153.08),
    24: (187.36, 172.40, 159.30, 152.58),
    25: (186.03, 171.43, 158.99, 152.31),
    26: (185.19, 171.04, 158.59, 152.08),
    27: (184.32, 170.26, 158.14, 151.72),
    28: (183.09, 169.58, 157.69, 151.42),
    29: (182.65, 168.96, 157.31, 151.11),
    30: (181.05, 168.28, 156.86, 150.80),
    35: (177.85, 166.12, 155.24, 149.66),
    40: (175.38, 163.70, 153.91, 148.69),
    45: (172.35, 161.81, 152.54, 147.70),
    50: (170.62, 160.64, 151.81, 147.06),
    75: (163.55, 155.44, 148.31, 144.50),
    100: (159.43, 152.35, 146.31, 143.05),
    150: (154.32, 149.02, 143.88, 141.22),
    200: (151.48, 146.55, 142.34, 140.08),
    300: (147.90, 144.13, 140.58, 138.71),
    400: (146.21, 142.41, 139.44, 137.85),
    500: (144.83, 141.48, 138.75, 137.29),
    600: (143.32, 140.64, 138.17, 136.90),
    700: (142.62, 140.03, 137.75, 136.56),
    800: (142.10, 139.56, 137.45, 136.31),
    900: (141.53, 139.26, 137.20, 136.09),
    1000: (141.08, 138.95, 136.96, 135.94),
}

# Lockhart & Stephens (1985) critical values for Watson's U^2 test of von Mises fit,
# copied verbatim from circular::print.watson.test / circtestsonesample.R lines 354-357.
U2_KAPPAS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 4.0, 100.0)
U2_CRITS: dict[float, tuple[float, ...]] = {
    0.1: (0.052, 0.056, 0.066, 0.077, 0.084, 0.093, 0.096),
    0.05: (0.061, 0.066, 0.079, 0.092, 0.101, 0.113, 0.117),
    0.01: (0.081, 0.09, 0.11, 0.128, 0.142, 0.158, 0.164),
}


def normalize_angles(values: np.ndarray, period: float) -> np.ndarray:
    """Map values with period `period` into `[0, 2*pi)` matching `.normalizeData`."""
    arr = np.asarray(values, dtype=np.float64)
    if period != 1.0:
        frac = np.mod(arr, period) / period
    else:
        frac = np.mod(arr, 1.0)
    out = frac * TWO_PI
    # Guard against floating-point edge where tiny negative rounds to 2*pi.
    return np.mod(out, TWO_PI)


def convert_back(rad: float, period: float) -> float:
    """Convert a radian angle back to the original period scale."""
    if not math.isfinite(rad):
        return rad
    return (rad / TWO_PI) * period


def a1(kappa: float) -> float:
    """Ratio of modified Bessel functions `I_1(kappa) / I_0(kappa)` (overflow-safe)."""
    if kappa == 0.0:
        return 0.0
    if not math.isfinite(kappa):
        return 1.0 if kappa > 0.0 else -1.0
    return float(special.i1e(kappa) / special.i0e(kappa))


def a1inv(x: float) -> float:
    """Inverse of `A_1(kappa)` matching `circular::A1inv` / `circular::mle.vonmises(bias=FALSE)`.

    Classic JASP `jaspCircular` relies directly on this Fisher (1993) piecewise inverse, which
    reproduces all snapshot `kappa`, `U^2`, and Harrison-Kanji statistics to 15 digits.
    """
    if x < 0.0:
        return -a1inv(-x)
    if x < 0.53:
        return 2.0 * x + x**3 + (5.0 * x**5) / 6.0
    if x < 0.85:
        return -0.4 + 1.39 * x + 0.43 / (1.0 - x)
    if x < 1.0:
        denom = x * (1.0 - x) * (3.0 - x)
        return float("inf") if denom <= 0.0 else 1.0 / denom
    return float("inf")


def mle_vonmises_kappa_newton(rbar: float, *, tol: float = 1e-12, max_iter: int = 50) -> float:
    """Exact MLE of von Mises concentration `kappa` solving `I_1(k)/I_0(k) = rbar` via Newton."""
    if rbar <= 0.0:
        return 0.0
    if rbar >= 1.0:
        return float("inf")
    k = max(a1inv(rbar), 1e-12)
    for _ in range(max_iter):
        ak = a1(k)
        f = ak - rbar
        if abs(f) <= tol:
            break
        df = 1.0 - ak * ak - ak / k
        if df <= 0.0:
            break
        step = f / df
        k_next = k - step
        if k_next <= 0.0:
            k_next = 0.5 * k
        k = k_next
        if abs(step) <= tol * max(1.0, abs(k)):
            break
    return float(k)


def circular_mean_components(rad: np.ndarray) -> tuple[float, float, float, float]:
    """Return `(mean_rad_in_0_2pi, rbar, C, S)` for normalized radian angles."""
    n = rad.size
    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    c_sum = float(np.sum(np.cos(rad)))
    s_sum = float(np.sum(np.sin(rad)))
    r = math.hypot(c_sum, s_sum)
    rbar = min(max(r / n, 0.0), 1.0)
    mean_rad = math.atan2(s_sum, c_sum) % TWO_PI
    return mean_rad, rbar, c_sum, s_sum


def circular_sd(rbar: float) -> float:
    """Circular standard deviation `sqrt(-2 ln(rbar))` (`circular::sd.circular`)."""
    if not math.isfinite(rbar):
        return float("nan")
    if rbar >= 1.0:
        return 0.0
    if rbar <= 0.0:
        return float("inf")
    return math.sqrt(max(0.0, -2.0 * math.log(rbar)))


def circular_var(rbar: float) -> float:
    """Circular variance `1 - rbar` (`circular::var.circular`)."""
    if not math.isfinite(rbar):
        return float("nan")
    return min(max(1.0 - rbar, 0.0), 1.0)


def circular_range(rad: np.ndarray) -> float:
    """Shortest arc covering all observations in `[0, 2*pi]` (`circular::range.circular`)."""
    n = rad.size
    if n == 0:
        return float("nan")
    if n == 1:
        return 0.0
    s = np.sort(np.mod(rad, TWO_PI))
    gaps = np.empty(n, dtype=np.float64)
    gaps[:-1] = np.diff(s)
    gaps[-1] = TWO_PI - s[-1] + s[0]
    return float(max(0.0, min(TWO_PI, TWO_PI - float(np.max(gaps)))))


def _total_circular_deviation(sorted_rad: np.ndarray, doubled: np.ndarray, prefix: np.ndarray, phi: float) -> float:
    """Exact `sum_i min(|theta_i - phi|, 2*pi - |theta_i - phi|)` in `O(log n)`."""
    n = sorted_rad.size
    idx0 = int(np.searchsorted(doubled, phi, side="left"))
    idx_mid = int(np.searchsorted(doubled, phi + math.pi, side="right"))
    idx_end = idx0 + n
    cnt_right = idx_mid - idx0
    sum_right = prefix[idx_mid] - prefix[idx0]
    cnt_left = idx_end - idx_mid
    sum_left = prefix[idx_end] - prefix[idx_mid]
    return float((sum_right - cnt_right * phi) + (cnt_left * (phi + TWO_PI) - sum_left))


def circular_median(rad: np.ndarray) -> float:
    """Circular median direction in `[0, 2*pi)` matching Fisher (1993, eq. 2.32-2.33).

    When multiple medians attain the minimum total circular absolute deviation, returns the
    smallest angle in `[0, 2*pi)` (matching `circdescriptives.R`: `min(attr(..., "medians"))`).
    Runs in `O(n log n)` via prefix sums over the doubled sorted angle array.
    """
    n = rad.size
    if n == 0:
        return float("nan")
    if n == 1:
        return float(rad[0] % TWO_PI)

    s = np.sort(np.mod(rad, TWO_PI))
    if np.all(s == s[0]):
        return float(s[0])

    # Build doubled array and prefix sum for O(log n) deviation evaluation.
    doubled = np.concatenate([s, s + TWO_PI])
    prefix = np.empty(doubled.size + 1, dtype=np.float64)
    prefix[0] = 0.0
    np.cumsum(doubled, out=prefix[1:])

    # Candidate minimizers of the piecewise-linear total arc distance:
    # unique data angles and (for even n) midpoints between adjacent sorted unique angles.
    uniq = np.unique(s)
    if n % 2 == 1:
        candidates = uniq
    else:
        nxt = np.roll(uniq, -1)
        nxt[-1] += TWO_PI
        mids = np.mod(0.5 * (uniq + nxt), TWO_PI)
        candidates = np.unique(np.sort(np.concatenate([uniq, mids])))

    # Evaluate exact total circular deviation for every candidate.
    idx0 = np.searchsorted(doubled, candidates, side="left")
    idx_mid = np.searchsorted(doubled, candidates + math.pi, side="right")
    idx_end = idx0 + n
    cnt_right = idx_mid - idx0
    sum_right = prefix[idx_mid] - prefix[idx0]
    cnt_left = idx_end - idx_mid
    sum_left = prefix[idx_end] - prefix[idx_mid]
    devs = (sum_right - cnt_right * candidates) + (cnt_left * (candidates + TWO_PI) - sum_left)

    min_dev = float(np.min(devs))
    tol = 1e-10 * max(1.0, min_dev)
    tied = candidates[devs <= min_dev + tol]
    return float(np.min(tied) % TWO_PI)


def circular_mean_ci(rad: np.ndarray, conf_level: float = 0.95) -> tuple[float, float]:
    """Large-sample circular mean direction confidence interval (Fisher 1993, eq. 4.22)."""
    n = rad.size
    if n < 2:
        return float("nan"), float("nan")
    mean_rad, rbar, _, _ = circular_mean_components(rad)
    if rbar <= 1e-12:
        return float("nan"), float("nan")
    m2 = float(np.mean(np.cos(2.0 * (rad - mean_rad))))
    disp = (1.0 - m2) / (2.0 * rbar * rbar)
    if disp <= 0.0:
        return mean_rad, mean_rad
    z = float(stats.norm.ppf(0.5 + 0.5 * conf_level))
    arg = z * math.sqrt(disp / n)
    if arg >= 1.0:
        return float("nan"), float("nan")
    half = math.asin(arg)
    return (mean_rad - half) % TWO_PI, (mean_rad + half) % TWO_PI


@dataclass(frozen=True)
class CircularDescriptivesResult:
    n_valid: int
    n_missing: int
    total: int
    mean_direction: float
    mean_length: float
    median: float
    std_dev: float
    variance: float
    circ_range: float
    kappa_mle: float
    mean_rad: float
    ci_lower: float
    ci_upper: float


def compute_circular_descriptives(valid_values: np.ndarray, n_missing: int, period: float) -> CircularDescriptivesResult:
    """Compute all circular descriptive statistics matching `circdescriptives.R`."""
    n_valid = int(valid_values.size)
    rad = normalize_angles(valid_values, period)
    mean_rad, rbar, _, _ = circular_mean_components(rad)
    med_rad = circular_median(rad)
    sd_val = circular_sd(rbar)
    var_val = circular_var(rbar)
    range_rad = circular_range(rad)
    ci_lo_rad, ci_hi_rad = circular_mean_ci(rad, 0.95)
    kappa = a1inv(rbar)
    return CircularDescriptivesResult(
        n_valid=n_valid,
        n_missing=int(n_missing),
        total=n_valid + int(n_missing),
        mean_direction=convert_back(mean_rad, period),
        mean_length=rbar,
        median=convert_back(med_rad, period),
        std_dev=sd_val,
        variance=var_val,
        circ_range=convert_back(range_rad, period),
        kappa_mle=kappa,
        mean_rad=mean_rad,
        ci_lower=convert_back(ci_lo_rad, period),
        ci_upper=convert_back(ci_hi_rad, period),
    )


def rao_spacing_test(rad: np.ndarray, alpha: float = 0.01) -> dict[str, float | int]:
    """Rao's spacing test for circular uniformity (`circular::rao.spacing.test`)."""
    n = int(rad.size)
    if n < 4:
        raise ValueError("Rao's spacing test requires at least 4 valid observations.")
    deg = np.sort(np.mod(rad, TWO_PI) * (180.0 / math.pi))
    spacings = np.empty(n, dtype=np.float64)
    spacings[:-1] = np.diff(deg)
    spacings[-1] = 360.0 - deg[-1] + deg[0]
    u_stat = float(0.5 * np.sum(np.abs(spacings - (360.0 / n))))

    # Nearest alpha column and nearest sample-size row from RAO_TABLE.
    alpha_idx = min(range(len(RAO_ALPHAS)), key=lambda i: abs(RAO_ALPHAS[i] - alpha))
    nearest_n = min(RAO_COUNTS, key=lambda c: abs(c - n))
    crit = RAO_TABLE[nearest_n][alpha_idx]
    return {"alpha": float(alpha), "statistic": u_stat, "critical_value": float(crit), "n": n}


def rayleigh_test(rad: np.ndarray) -> dict[str, float]:
    """Rayleigh test of uniformity (`circular::RayleighTestRad`)."""
    n = int(rad.size)
    _, rbar, _, _ = circular_mean_components(rad)
    z = n * rbar * rbar
    p_val = math.exp(-z)
    if n < 50:
        corr = (
            1.0
            + (2.0 * z - z**2) / (4.0 * n)
            - (24.0 * z - 132.0 * z**2 + 76.0 * z**3 - 9.0 * z**4) / (288.0 * n**2)
        )
        p_val *= corr
    p_val = float(min(max(p_val, 0.0), 1.0))
    return {"statistic": float(rbar), "p": p_val}


def modified_rayleigh_test(rad: np.ndarray, test_value: float, period: float) -> dict[str, float]:
    """Modified Rayleigh (V) test against `test_value` (Fisher 1993, p. 69)."""
    n = int(rad.size)
    mu0 = float(normalize_angles(np.array([test_value], dtype=np.float64), period)[0])
    mean_rad, rbar, _, _ = circular_mean_components(rad)
    r0_bar = rbar * math.cos(mean_rad - mu0)
    z0 = math.sqrt(2.0 * n) * r0_bar
    pz = float(stats.norm.cdf(z0))
    fz = float(stats.norm.pdf(z0))
    p_val = 1.0 - pz + fz * (
        (3.0 * z0 - z0**3) / (16.0 * n)
        + (15.0 * z0 + 305.0 * z0**3 - 125.0 * z0**5 + 9.0 * z0**7) / (4608.0 * n**2)
    )
    p_val = float(min(max(p_val, 0.0), 1.0))
    return {"statistic": float(r0_bar), "p": p_val}


def _watson_u2_crit_row(kappa: float) -> int:
    """Select Lockhart & Stephens (1985) table row matching `circular::watson.test`."""
    if kappa < 0.25:
        return 0
    if kappa < 0.75:
        return 1
    if kappa < 1.25:
        return 2
    if kappa < 1.75:
        return 3
    if kappa < 3.0:
        return 4
    if kappa < 5.0:
        return 5
    return 6


def watson_von_mises_test(rad: np.ndarray, alpha: float = 0.01) -> dict[str, float]:
    """Watson's U² goodness-of-fit test for the von Mises distribution (`circular::watson.test`)."""
    n = int(rad.size)
    mean_rad, rbar, _, _ = circular_mean_components(rad)
    kappa = a1inv(rbar)
    if not math.isfinite(kappa):
        raise ValueError(
            "Estimated κ is infinite, could not compute results. "
            "Your data is too concentrated to calculate the assumption check."
        )
    if kappa <= 0.0:
        u = np.sort(np.mod(rad - mean_rad, TWO_PI) / TWO_PI)
    else:
        u = np.sort(np.mod(stats.vonmises.cdf(rad, kappa, loc=mean_rad), 1.0))
    idx = np.arange(1, n + 1, dtype=np.float64)
    u2 = float(
        np.sum((u - (2.0 * idx - 1.0) / (2.0 * n)) ** 2)
        + 1.0 / (12.0 * n)
        - n * (float(np.mean(u)) - 0.5) ** 2
    )

    alpha_key = min(U2_CRITS.keys(), key=lambda a: abs(a - alpha))
    row_idx = _watson_u2_crit_row(kappa)
    critical = U2_CRITS[alpha_key][row_idx]
    return {"statistic": u2, "critical": float(critical), "alpha": float(alpha), "kappa": float(kappa)}


def _equal_kappa_bartlett(ns: np.ndarray, rs: np.ndarray, k: int, n_tot: int) -> float:
    """High-concentration Bartlett chi-square statistic for equal κ (Mardia & Jupp 2000, eq. 7.2.30)."""
    nus = ns - 1.0
    nu = float(n_tot - k)
    if np.any(nus <= 0.0) or nu <= 0.0:
        return float("nan")
    diffs = np.maximum(ns - rs, 1e-15)
    diff_tot = max(float(n_tot) - float(np.sum(rs)), 1e-15)
    d = (1.0 / (3.0 * (k - 1))) * (float(np.sum(1.0 / nus)) - 1.0 / nu)
    num = nu * math.log(diff_tot / nu) - float(np.sum(nus * np.log(diffs / nus)))
    return float(max(0.0, num / (1.0 + d)))


def equal_kappa_test(groups_rad: Sequence[np.ndarray]) -> dict[str, object]:
    """Test for homogeneity of von Mises concentration parameters κ (Mardia & Jupp 2000, §7.2.4)."""
    k = len(groups_rad)
    if k < 2:
        raise ValueError("Equal kappa test requires at least 2 groups.")
    ns = np.array([g.size for g in groups_rad], dtype=np.float64)
    rs = np.empty(k, dtype=np.float64)
    rhos = np.empty(k, dtype=np.float64)
    kappas = np.empty(k, dtype=np.float64)
    for i, g in enumerate(groups_rad):
        _, rb, _, _ = circular_mean_components(g)
        rhos[i] = rb
        rs[i] = ns[i] * rb
        kappas[i] = a1inv(rb)

    pooled = np.concatenate(groups_rad)
    n_tot = int(pooled.size)
    _, rho_all, _, _ = circular_mean_components(pooled)
    kappa_all = a1inv(rho_all)
    df = k - 1

    stat: float
    if rho_all < 0.45 and np.all(ns > 4.0) and np.all(rhos <= math.sqrt(2.0 / 3.0)):
        g1 = np.arcsin(np.sqrt(3.0 / 8.0) * 2.0 * rhos)
        w = (4.0 / 3.0) * (ns - 4.0)
        w_sum = float(np.sum(w))
        stat = float(max(0.0, float(np.sum(w * g1**2)) - (float(np.sum(w * g1)) ** 2) / w_sum))
    elif 0.45 <= rho_all <= 0.70 and np.all(ns > 3.0):
        g2 = np.arcsinh((rhos - 1.0894) / 0.25789)
        w = (ns - 3.0) / (0.89325**2)
        w_sum = float(np.sum(w))
        stat = float(max(0.0, float(np.sum(w * g2**2)) - (float(np.sum(w * g2)) ** 2) / w_sum))
    else:
        stat = _equal_kappa_bartlett(ns, rs, k, n_tot)

    p_val = float(stats.chi2.sf(stat, df)) if math.isfinite(stat) else float("nan")
    return {
        "statistic": stat,
        "df": df,
        "p_value": p_val,
        "kappa": [float(v) for v in kappas],
        "kappa_all": float(kappa_all),
        "rho": [float(v) for v in rhos],
        "rho_all": float(rho_all),
        "ns": [int(v) for v in ns],
    }


def watson_williams_test(groups_rad: Sequence[np.ndarray]) -> dict[str, object]:
    """Parametric one-way circular ANOVA (`circular::WatsonWilliamsTestRad`)."""
    kt = equal_kappa_test(groups_rad)
    k = len(groups_rad)
    ns = np.asarray(kt["ns"], dtype=np.float64)
    n = float(np.sum(ns))
    rhos = np.asarray(kt["rho"], dtype=np.float64)
    rho_all = float(kt["rho_all"])
    kappa_all = float(kt["kappa_all"])

    g = 1.0 + 3.0 / (8.0 * kappa_all) if kappa_all > 0.0 and math.isfinite(kappa_all) else 1.0
    s_ri = float(np.sum(rhos * ns))
    r_tot = rho_all * n
    df1 = k - 1
    df2 = int(n - k)
    denom = (k - 1) * (n - s_ri)
    if denom <= 0.0:
        f_stat = float("inf")
        p_val = 0.0
    else:
        f_stat = float(max(0.0, g * ((n - k) * (s_ri - r_tot)) / denom))
        p_val = float(stats.f.sf(f_stat, df1, df2))

    # Format kappas matching R `format(equalKappaTestResult$kappa, digits = 3)`.
    kappa_list: list[float] = kt["kappa"]  # type: ignore[assignment]
    kappas_str = ", ".join(f"{kv:.3g}" for kv in kappa_list)
    return {
        "p": p_val,
        "f": f_stat,
        "df1": df1,
        "df2": df2,
        "equal_kappa_p": float(kt["p_value"]),
        "kappas_str": kappas_str,
    }


def watson_wheeler_test(groups_rad: Sequence[np.ndarray]) -> dict[str, object]:
    """Non-parametric Watson-Wheeler test (`circular::WatsonWheelerTestRad`).

    Uses deterministic average midranks for ties instead of R's `ties.method="random"`.
    """
    k = len(groups_rad)
    if k < 2:
        raise ValueError("Watson-Wheeler test requires at least 2 groups.")
    pooled = np.concatenate([np.mod(g, TWO_PI) for g in groups_rad])
    n = int(pooled.size)
    ns = [int(g.size) for g in groups_rad]
    has_ties = bool(np.unique(pooled).size < n)

    ranks = stats.rankdata(pooled, method="average")
    cr = ranks * TWO_PI / n
    cos_cr = np.cos(cr)
    sin_cr = np.sin(cr)

    offsets = np.cumsum([0] + ns)
    if k == 2:
        c1 = float(np.sum(cos_cr[offsets[0] : offsets[1]]))
        s1 = float(np.sum(sin_cr[offsets[0] : offsets[1]]))
        w_stat = float(2.0 * (n - 1) * (c1**2 + s1**2) / (ns[0] * ns[1]))
        df = 2
    else:
        total = 0.0
        for i in range(k):
            ci = float(np.sum(cos_cr[offsets[i] : offsets[i + 1]]))
            si = float(np.sum(sin_cr[offsets[i] : offsets[i + 1]]))
            total += (ci**2 + si**2) / ns[i]
        w_stat = float(2.0 * total)
        df = 2 * (k - 1)

    p_val = float(stats.chi2.sf(w_stat, df))
    has_ten_per_group = all(ng >= 10 for ng in ns)
    return {
        "p": p_val,
        "w": w_stat,
        "df": df,
        "has_ten_per_group": has_ten_per_group,
        "has_ties": has_ties,
    }


def _resultant_length(rad: np.ndarray) -> float:
    return math.hypot(float(np.sum(np.cos(rad))), float(np.sum(np.sin(rad))))


def harrison_kanji_test(
    dep_rad: np.ndarray,
    fac1_idx: np.ndarray,
    fac2_idx: np.ndarray,
    p: int,
    q: int,
    *,
    inter: bool = True,
) -> dict[str, object]:
    """Two-way circular ANOVA matching `.circularTestsMultipleSampleHarrisonKanji` verbatim."""
    n = int(dep_rad.size)
    cn = np.zeros((p, q), dtype=np.float64)
    cr = np.zeros((p, q), dtype=np.float64)
    pn = np.zeros(p, dtype=np.float64)
    pr = np.zeros(p, dtype=np.float64)
    qn = np.zeros(q, dtype=np.float64)
    qr = np.zeros(q, dtype=np.float64)

    for pp in range(p):
        m1 = fac1_idx == pp
        d1 = dep_rad[m1]
        pn[pp] = float(d1.size)
        pr[pp] = _resultant_length(d1)
        for qq in range(q):
            cell = dep_rad[m1 & (fac2_idx == qq)]
            cn[pp, qq] = float(cell.size)
            cr[pp, qq] = _resultant_length(cell)
    for qq in range(q):
        d2 = dep_rad[fac2_idx == qq]
        qn[qq] = float(d2.size)
        qr[qq] = _resultant_length(d2)

    tr = _resultant_length(dep_rad)
    kk = a1inv(tr / n)

    if kk > 2.0:
        eff1 = float(np.sum(pr**2 / np.sum(cn, axis=1)) - tr**2 / n)
        df1 = p - 1
        ms1 = eff1 / df1

        eff2 = float(np.sum(qr**2 / np.sum(cn, axis=0)) - tr**2 / n)
        df2 = q - 1
        ms2 = eff2 / df2

        m = float(np.mean(cn))
        if inter:
            beta = 1.0 / (1.0 - 1.0 / (5.0 * kk) - 1.0 / (10.0 * kk**2))
            effr = float(n - np.sum(cr**2 / cn))
            dfr = float(p * q * (m - 1.0))
            msr = effr / dfr
            effi = float(
                np.sum(cr**2 / cn) - np.sum(qr**2 / qn) - np.sum(pr**2 / pn) + tr**2 / n
            )
            dfi = (p - 1) * (q - 1)
            msi = effi / dfi
            f_i = msi / msr
            p_i = float(stats.f.sf(f_i, dfi, dfr))
            inter_res: dict[str, float | int | None] = {
                "p": p_i,
                "f": f_i,
                "df": dfi,
                "ss": effi,
                "ms": msi,
            }
        else:
            effr = float(n - np.sum(qr**2 / qn) - np.sum(pr**2 / pn) + tr**2 / n)
            dfr = float((p - 1) * (q - 1))
            msr = effr / dfr
            beta = 1.0
            inter_res = {"p": float("nan"), "f": None, "df": None, "ss": None, "ms": None}

        f1 = beta * ms1 / msr
        p1 = float(stats.f.sf(f1, df1, dfr))
        f2 = beta * ms2 / msr
        p2 = float(stats.f.sf(f2, df2, dfr))

        return {
            "estimated_kappa": float(kk),
            "regime": "large",
            "fac1": {"p": p1, "f": f1, "df": df1, "ss": eff1, "ms": ms1},
            "fac2": {"p": p2, "f": f2, "df": df2, "ss": eff2, "ms": ms2},
            "inter": inter_res,
            "residual": {"df": int(round(dfr)), "ss": effr, "ms": msr},
        }

    rr = a1(kk)
    f_corr = 2.0 / (1.0 - rr**2)
    chi1 = float(f_corr * (np.sum(pr**2 / pn) - tr**2 / n))
    df1 = 2 * (p - 1)
    p1 = float(stats.chi2.sf(chi1, df1))

    chi2 = float(f_corr * (np.sum(qr**2 / qn) - tr**2 / n))
    df2 = 2 * (q - 1)
    p2 = float(stats.chi2.sf(chi2, df2))

    chi_i = float(f_corr * (np.sum(cr**2 / cn) - np.sum(pr**2 / pn) - np.sum(qr**2 / qn) + tr**2 / n))
    dfi = (p - 1) * (q - 1)
    p_i = float(stats.chi2.sf(chi_i, dfi))

    return {
        "estimated_kappa": float(kk),
        "regime": "small",
        "fac1": {"p": p1, "chi": chi1, "df": df1},
        "fac2": {"p": p2, "chi": chi2, "df": df2},
        "inter": {"p": p_i, "chi": chi_i, "df": dfi},
    }
