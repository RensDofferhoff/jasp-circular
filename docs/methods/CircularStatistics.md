# Methods Card: Circular Statistics (`jaspCircularNeo`)

> **Tier 2 Analysis Specification** — Maps QML options, angular normalization, circular descriptive statistics, one-sample uniformity and von Mises goodness-of-fit tests, multi-sample circular ANOVA tests, `@jasp.step` caching, tables, Vega-Lite v6 circular plots, and footnotes across all analyses in `jasp-circular` (`src/jasp_circular/`).

- **Module ID:** `jaspCircularNeo` (`jasp_circular`)
- **Analysis ID(s):** `CircularStatisticsDescriptives`, `CircularStatisticsOneSampleTests`, `CircularStatisticsMultipleSampleTests`
- **Python Source Files:** `src/jasp_circular/__init__.py`, `_common.py`, `stats.py`, `descriptives.py`, `one_sample.py`, `multiple_sample.py`, `plots.py`
- **Core Statistical Engine & Tier 1 References:** Dedicated pure NumPy/SciPy circular statistics kernel (`jasp_circular.stats`: `normalize_angles`, `circular_mean_components`, `circular_median`, `circular_sd`, `circular_var`, `circular_range`, `circular_mean_ci`, `a1`, `a1inv`, `mle_vonmises_kappa_newton`, `rao_spacing_test`, `rayleigh_test`, `modified_rayleigh_test`, `watson_von_mises_test`, `equal_kappa_test`, `watson_williams_test`, `watson_wheeler_test`, `harrison_kanji_test`). Does not directly call `jasp_stats` numeric primitives; shares NEO dataset coercion, factor-level ordering, and foundational summary/inference conventions documented in [Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md) and [Chapter 02: Nonparametric, Correlations, Post-Hoc & Resampling](../../../../packages/jasp-stats/docs/methods/02-nonparametric-correlations-posthoc-resampling.md).
- **Reference R Implementation:** `jaspCircular` + `circular 0.4-93` (`mean.circular`, `rho.circular`, `median.circular`, `sd.circular`, `var.circular`, `range.circular`, `A1inv`, `mle.vonmises`, `rao.spacing.test`, `rayleigh.test`, `watson.test`, `equal.kappa.test`, `watson.williams.test`, `watson.wheeler.test`) + Harrison–Kanji two-way circular ANOVA (`Harrison, Kanji & Gadsden, 2016`).

---

## 1. Statistical Models, Estimators & Formulas

### 1.1 Angular Period Normalization & von Mises Concentration (`stats.py`)

Given raw observations $x_1, \dots, x_n$ measured on a positive finite period $P > 0$ (`pi` $\mapsto \pi$, `pi2` $\mapsto 2\pi$, or `custom` $\mapsto \text{customPeriod}$), `normalize_angles` maps every observation to the canonical circle $\theta_i \in [0, 2\pi)$ and `convert_back` maps radian summary locations and spans back to $[0, P)$:

```math
\theta_i = \left(\frac{x_i \bmod P}{P} \cdot 2\pi\right) \bmod 2\pi,
\qquad
\mathrm{convert\_back}(\phi, P) = \frac{\phi}{2\pi} P.
\tag{1}
```

The mean resultant vector components $(C, S)$, resultant length $R$, mean resultant length $\bar{R} \in [0, 1]$, and circular mean direction $\bar{\theta} \in [0, 2\pi)$ (`circular_mean_components`) are:

```math
C = \sum_{i=1}^{n} \cos\theta_i,
\qquad
S = \sum_{i=1}^{n} \sin\theta_i,
\qquad
R = \sqrt{C^2 + S^2},
\qquad
\bar{R} = \mathrm{clip}\!\left(\frac{R}{n}, 0, 1\right),
\qquad
\bar{\theta} = \mathrm{atan2}(S, C) \bmod 2\pi.
\tag{2}
```

The von Mises concentration ratio $A_1(\kappa) = I_1(\kappa) / I_0(\kappa)$ (`a1`) is evaluated overflow-safely via exponentially scaled modified Bessel functions `scipy.special.i1e(kappa) / scipy.special.i0e(kappa)`. To match `jaspCircular` and `circular::A1inv` / `circular::mle.vonmises(bias = FALSE)`, all analysis estimators obtain $\hat{\kappa} = A_1^{-1}(\bar{R})$ via Fisher's (1993) piecewise rational approximation (`a1inv`):

```math
A_1^{-1}(x) =
\begin{cases}
2x + x^3 + \dfrac{5}{6} x^5, & 0 \le x < 0.53, \\[6pt]
-0.4 + 1.39x + \dfrac{0.43}{1 - x}, & 0.53 \le x < 0.85, \\[6pt]
\dfrac{1}{x(1 - x)(3 - x)}, & 0.85 \le x < 1, \\[6pt]
+\infty, & x \ge 1,
\end{cases}
\tag{3}
```

with odd symmetry $A_1^{-1}(-x) = -A_1^{-1}(x)$ for $x < 0$. An exact Newton solver `mle_vonmises_kappa_newton` solving $A_1(\kappa) = \bar{R}$ using $A_1'(\kappa) = 1 - A_1(\kappa)^2 - A_1(\kappa)/\kappa$ (`tol = 1e-12`, `max_iter = 50`) is also provided in `stats.py` as a utility.

---

### 1.2 Circular Descriptives (`CircularStatisticsDescriptives`)

For $n \ge 1$ valid observations (`compute_circular_descriptives`):

- **Mean Direction:** `convert_back` applied to $(\bar{\theta}, P)$ (original period scale).
- **Mean Resultant Length:** $\bar{R} \in [0, 1]$ (dimensionless on $2\pi$).
- **Circular Variance & Standard Deviation (`circular_var`, `circular_sd`):**
  ```math
  V_{\mathrm{circ}} = 1 - \bar{R},
  \qquad
  s_{\mathrm{circ}} =
  \begin{cases}
  0, & \bar{R} \ge 1, \\
  +\infty, & \bar{R} \le 0, \\
  \sqrt{-2 \ln \bar{R}}, & 0 < \bar{R} < 1.
  \end{cases}
  \tag{4}
  ```
- **Circular Range (`circular_range`):** Sort $\theta_{(1)} \le \dots \le \theta_{(n)}$ in $[0, 2\pi)$ and form the $n$ circular gaps $g_j = \theta_{(j+1)} - \theta_{(j)}$ ($j = 1, \dots, n - 1$) and $g_n = 2\pi - \theta_{(n)} + \theta_{(1)}$; the shortest covering arc is $w = 2\pi - \max_j g_j$ ($0$ for $n = 1$), reported via `convert_back` on $(w, P)$.
- **Circular Median (`circular_median`):** Minimizes total circular absolute deviation (Fisher 1993, Eqs. 2.32–2.33):
  ```math
  \tilde{\theta} = \min \arg\min_{\phi \in \mathcal{C}} \sum_{i=1}^{n} \min\!\bigl(|\theta_i - \phi|,\; 2\pi - |\theta_i - \phi|\bigr),
  \tag{5}
  ```
  where the candidate set $\mathcal{C}$ consists of unique sorted data angles (odd $n$) or unique angles plus midpoints between adjacent unique angles (even $n$). Deviations are evaluated in $O(n \log n)$ using binary search and prefix sums over the doubled sorted array $[\theta_{(1)}, \dots, \theta_{(n)}, \theta_{(1)} + 2\pi, \dots, \theta_{(n)} + 2\pi]$; ties within relative tolerance $10^{-10} \max(1, D_{\min})$ resolve to the smallest angle in $[0, 2\pi)$, converted back to $[0, P)$.
- **Auxiliary Large-Sample Mean Direction CI (`circular_mean_ci`):** Computed inside `CircularDescriptivesResult` (95% level) via Fisher (1993, Eq. 4.22) with second central cosine moment $\hat{m}_2 = n^{-1}\sum_{i=1}^{n}\cos(2(\theta_i - \bar{\theta}))$, dispersion $\hat{\delta} = (1 - \hat{m}_2) / (2\bar{R}^2)$, and half-width $\arcsin(z_{1-\alpha/2}\sqrt{\hat{\delta}/n})$ when the argument is strictly below $1$ (not displayed as a table row in `circularDescriptivesTable`).

---

### 1.3 One-Sample Uniformity & von Mises Goodness-of-Fit Tests (`CircularStatisticsOneSampleTests`)

1. **Rao's Spacing Test (`rao_spacing_test`, requires $n \ge 4$):** Convert $\theta_i$ to sorted degrees $d_{(1)} \le \dots \le d_{(n)} \in [0, 360)$ and form adjacent arc spacings $T_j = d_{(j+1)} - d_{(j)}$ ($j = 1, \dots, n - 1$), $T_n = 360 - d_{(n)} + d_{(1)}$:
   ```math
   U = \frac{1}{2} \sum_{j=1}^{n} \left|T_j - \frac{360}{n}\right|.
   \tag{6}
   ```
   The critical value is looked up in `RAO_TABLE` (43 sample-size rows $n \in \lbrace 4, \dots, 30, 35, 40, 45, 50, 75, 100, 150, 200, 300, \dots, 1000 \rbrace$ and $\alpha \in \lbrace 0.001, 0.01, 0.05, 0.1 \rbrace$) using nearest $n$ and nearest $\alpha$. Reject uniformity when $U$ exceeds the critical value.

2. **Rayleigh Test (`rayleigh_test`):** Reports $\bar{R}$ as the test statistic; with $Z = n \bar{R}^2$, the $p$ value uses the exact asymptotic exponential tail plus the finite-sample correction for $n < 50$ (`circular::RayleighTestRad`):
   ```math
   p = \mathrm{clip}\!\left(e^{-Z} \left[1 + \mathbf{1}_{n < 50}\!\left(\frac{2Z - Z^2}{4n} - \frac{24Z - 132Z^2 + 76Z^3 - 9Z^4}{288 n^2}\right)\right],\; 0,\; 1\right).
   \tag{7}
   ```

3. **Modified Rayleigh / V Test (`modified_rayleigh_test`):** Tests uniformity against unimodality with known mean direction $\mu_0$ obtained via `normalize_angles` on `testValue` and period $P$ (Fisher 1993, p. 69). Reports $\bar{R}_0 = \bar{R} \cos(\bar{\theta} - \mu_0)$ with $z_0 = \sqrt{2n} \bar{R}_0$:
   ```math
   p = \mathrm{clip}\!\left(1 - \Phi(z_0) + \phi(z_0)\!\left[\frac{3 z_0 - z_0^3}{16 n} + \frac{15 z_0 + 305 z_0^3 - 125 z_0^5 + 9 z_0^7}{4608 n^2}\right],\; 0,\; 1\right).
   \tag{8}
   ```

4. **Watson's $U^2$ von Mises Goodness-of-Fit Test (`watson_von_mises_test`):** Estimates $(\bar{\theta}, \hat{\kappa})$ with $\hat{\kappa} = A_1^{-1}(\bar{R})$ (error if $\hat{\kappa} = +\infty$), transforms observations via the fitted von Mises CDF $u_i = F_{\mathrm{vM}}(\theta_i; \bar{\theta}, \hat{\kappa}) \bmod 1$ (or $(\theta_i - \bar{\theta}) \bmod 2\pi / 2\pi$ when $\hat{\kappa} \le 0$), sorts $u_{(1)} \le \dots \le u_{(n)}$, and computes:
   ```math
   U^2 = \sum_{i=1}^{n} \left(u_{(i)} - \frac{2i - 1}{2n}\right)^2 + \frac{1}{12n} - n\left(\bar{u} - \frac{1}{2}\right)^2.
   \tag{9}
   ```
   The critical value is selected from the Lockhart & Stephens (1985) table (`U2_CRITS`) at nearest $\alpha \in \lbrace 0.1, 0.05, 0.01 \rbrace$ and $\hat{\kappa}$ bin boundaries $(0.25, 0.75, 1.25, 1.75, 3.0, 5.0)$ representing $\kappa \in \lbrace 0, 0.5, 1.0, 1.5, 2.0, 4.0, 100 \rbrace$.

---

### 1.4 Multiple-Sample Circular Tests (`CircularStatisticsMultipleSampleTests`)

Let $k \ge 2$ groups have sizes $n_j$, resultant lengths $R_j$, mean resultant lengths $\bar{R}_j = R_j / n_j$, estimated concentrations $\hat{\kappa}_j = A_1^{-1}(\bar{R}_j)$, total sample size $N = \sum_{j=1}^{k} n_j$, pooled resultant length $R_{\mathrm{tot}}$, pooled $\bar{R}_{\mathrm{all}} = R_{\mathrm{tot}} / N$, and $\hat{\kappa}_{\mathrm{all}} = A_1^{-1}(\bar{R}_{\mathrm{all}})$.

1. **Homogeneity of Concentration Test (`equal_kappa_test`, Mardia & Jupp 2000, §7.2.4):** Invoked internally by `watson_williams_test` to check the equal $\kappa$ assumption ($\mathrm{df} = k - 1$, $\chi^2_{k-1}$ upper tail):
   - **Low concentration** ($\bar{R}_{\mathrm{all}} < 0.45$, all $n_j > 4$, all $\bar{R}_j \le \sqrt{2/3}$): $g_{1j} = \arcsin(\sqrt{3/8}\cdot 2\bar{R}_j)$, $w_j = \frac{4}{3}(n_j - 4)$, $U_{\kappa} = \sum w_j g_{1j}^2 - (\sum w_j g_{1j})^2 / \sum w_j$.
   - **Moderate concentration** ($0.45 \le \bar{R}_{\mathrm{all}} \le 0.70$, all $n_j > 3$): $g_{2j} = \mathrm{arcsinh}((\bar{R}_j - 1.0894)/0.25789)$, $w_j = (n_j - 3)/0.89325^2$, $U_{\kappa} = \sum w_j g_{2j}^2 - (\sum w_j g_{2j})^2 / \sum w_j$.
   - **High concentration / fallback** (`_equal_kappa_bartlett`, Mardia & Jupp 2000, Eq. 7.2.30): with $\nu_j = n_j - 1$, $\nu = N - k$, and $d = \frac{1}{3(k-1)}(\sum \nu_j^{-1} - \nu^{-1})$,
     ```math
     U_{\kappa} = \frac{\nu \ln\!\bigl((N - \sum_{j=1}^k R_j)/\nu\bigr) - \sum_{j=1}^k \nu_j \ln\!\bigl((n_j - R_j)/\nu_j\bigr)}{1 + d}.
     \tag{10}
     ```

2. **Watson–Williams One-Way Parametric Circular ANOVA (`watson_williams_test`):** Tests equality of mean directions across $k$ von Mises populations sharing common $\kappa$, using correction factor $g = 1 + 3 / (8\hat{\kappa}_{\mathrm{all}})$ (or $1$ if $\hat{\kappa}_{\mathrm{all}} \le 0$ or non-finite):
   ```math
   F = g \, \frac{(N - k)\left(\sum_{j=1}^{k} R_j - R_{\mathrm{tot}}\right)}{(k - 1)\left(N - \sum_{j=1}^{k} R_j\right)},
   \qquad
   F \sim F_{k - 1,\, N - k}.
   \tag{11}
   ```
   When the denominator is $\le 0$, sets $F = +\infty$, $p = 0$. Emits a table warning if the internal `equal_kappa_test` yields $p < 0.05$.

3. **Watson–Wheeler One-Way Nonparametric Test (`watson_wheeler_test`):** Pools all $N$ normalized angles $\theta \in [0, 2\pi)$, assigns deterministic average midranks $r_i \in [1, N]$ (`scipy.stats.rankdata(..., method="average")`), converts to uniform circular scores $\gamma_i = 2\pi r_i / N$, and computes group sums $C_j = \sum_{i \in G_j} \cos \gamma_i$, $S_j = \sum_{i \in G_j} \sin \gamma_i$:
   ```math
   W =
   \begin{cases}
   \dfrac{2(N - 1)(C_1^2 + S_1^2)}{n_1 n_2}, & k = 2 \quad (\mathrm{df} = 2), \\[10pt]
   2 \displaystyle\sum_{j=1}^{k} \frac{C_j^2 + S_j^2}{n_j}, & k \ge 3 \quad (\mathrm{df} = 2(k - 1)),
   \end{cases}
   \qquad
   p = 1 - F_{\chi^2_{\mathrm{df}}}(W).
   \tag{12}
   ```

4. **Harrison–Kanji Two-Way Circular ANOVA (`harrison_kanji_test`):** Evaluates the first two fixed factors ($p \ge 2$ and $q \ge 2$ observed levels) with interaction (`inter = True`). Let $n_{ab}$ and $R_{ab}$ denote cell counts and cell resultant lengths, $n_{a\cdot}, R_{a\cdot}$ and $n_{\cdot b}, R_{\cdot b}$ denote marginal counts and marginal resultant lengths, $R_{\mathrm{tot}}$ the grand resultant length, and $\hat{\kappa} = A_1^{-1}(R_{\mathrm{tot}} / N)$:
   - **Large concentration ($\hat{\kappa} > 2$):** Uses $F$ tests with mean cell size $\bar{m} = (pq)^{-1}\sum_{a,b} n_{ab}$, residual $\mathrm{df}_r = pq(\bar{m} - 1)$, and Harrison–Kanji main-effect correction $\beta = (1 - 1/(5\hat{\kappa}) - 1/(10\hat{\kappa}^2))^{-1}$:
     ```math
     \begin{aligned}
     \mathrm{SS}_1 &= \sum_{a=1}^{p} \frac{R_{a\cdot}^2}{n_{a\cdot}} - \frac{R_{\mathrm{tot}}^2}{N}, &
     \mathrm{SS}_2 &= \sum_{b=1}^{q} \frac{R_{\cdot b}^2}{n_{\cdot b}} - \frac{R_{\mathrm{tot}}^2}{N}, \\[6pt]
     \mathrm{SS}_{12} &= \sum_{a,b} \frac{R_{ab}^2}{n_{ab}} - \sum_{a=1}^{p} \frac{R_{a\cdot}^2}{n_{a\cdot}} - \sum_{b=1}^{q} \frac{R_{\cdot b}^2}{n_{\cdot b}} + \frac{R_{\mathrm{tot}}^2}{N}, &
     \mathrm{SS}_r &= N - \sum_{a,b} \frac{R_{ab}^2}{n_{ab}}, \\[6pt]
     F_1 &= \beta \frac{\mathrm{MS}_1}{\mathrm{MS}_r}, \qquad F_2 = \beta \frac{\mathrm{MS}_2}{\mathrm{MS}_r}, \qquad F_{12} = \frac{\mathrm{MS}_{12}}{\mathrm{MS}_r},
     \end{aligned}
     \tag{13}
     ```
     evaluated against $F_{\mathrm{df}_1, \mathrm{df}_r}$ ($\mathrm{df}_1 = p - 1$), $F_{\mathrm{df}_2, \mathrm{df}_r}$ ($\mathrm{df}_2 = q - 1$), and $F_{\mathrm{df}_{12}, \mathrm{df}_r}$ ($\mathrm{df}_{12} = (p - 1)(q - 1)$).
   - **Small concentration ($\hat{\kappa} \le 2$):** Uses $\chi^2$ tests with factor $c_{\kappa} = 2 / (1 - A_1(\hat{\kappa})^2)$:
     ```math
     \chi^2_1 = c_{\kappa}\,\mathrm{SS}_1 \;\; (\mathrm{df} = 2(p - 1)), \qquad
     \chi^2_2 = c_{\kappa}\,\mathrm{SS}_2 \;\; (\mathrm{df} = 2(q - 1)), \qquad
     \chi^2_{12} = c_{\kappa}\,\mathrm{SS}_{12} \;\; (\mathrm{df} = (p - 1)(q - 1)).
     \tag{14}
     ```

---

## 2. QML Option Mapping & Defaults

| Analysis | QML Option | Python Field | Default | Role & Dispatch |
|---|---|---|---|---|
| **Shared (`Period.qml`)** | `period`, `customPeriod` | `period`, `custom_period` | `"pi2"`, `360.0` | Resolves $P \in \lbrace \pi, 2\pi, \text{customPeriod} \rbrace$ in `resolve_period`. |
| **Descriptives** | `variables`, `splitVariable` | `variables`, `split_variable` | `[]`, `""` | Scale variables to summarize; optional nominal split factor. |
| **Descriptives (Stats)** | `meanDirection`, `meanLength`, `median`, `standardDeviation`, `variance`, `range` | `mean_direction`, `mean_length`, `median`, `standard_deviation`, `variance`, `circ_range` (alias `"range"`) | `True`, `False`, `False`, `True`, `False`, `False` | Toggles rows in `circularDescriptivesTable` (`Valid` and `Missing` are always included). |
| **Descriptives (Plots)** | `distributionPlot`, `distributionPlotPointStack`, `distributionPlotMeanVector`, `distributionPlotHistogram` | `distribution_plot`, `distribution_plot_point_stack`, `distribution_plot_mean_vector`, `distribution_plot_histogram` | All `False` | Builds 320x320 Vega-Lite v6 circular distribution plots via `build_circular_distribution_plot`. |
| **One-Sample** | `variables`, `splitVariable` | `variables`, `split_variable` | `[]`, `""` | Scale variables and optional nominal split factor. |
| **One-Sample (Tests)** | `rao`, `raoAlpha`, `rayleigh`, `modifiedRayleigh`, `testValue` | `rao`, `rao_alpha`, `rayleigh`, `modified_rayleigh`, `test_value` | `True`, `"0.01"`, `False`, `False`, `180.0` | Uniformity tests in `oneSampleTable`; `raoAlpha` $\in \lbrace 0.001, 0.01, 0.05, 0.1 \rbrace$. |
| **One-Sample (Fit)** | `vonMisesCheck`, `vonMisesCheckAlpha` | `von_mises_check`, `von_mises_check_alpha` | `False`, `"0.01"` | Watson $U^2$ goodness-of-fit in `vonMisesCheckTable` (accepts `0.001`/`0.01`/`0.05`/`0.1`, mapped to nearest Lockhart–Stephens column $0.01, 0.05, 0.1$). |
| **Multiple-Sample** | `dependent`, `fixedFactors` | `dependent`, `fixed_factors` | `""`, `[]` | Dependent scale angle and one or more nominal grouping factors (Harrison–Kanji uses the first two). |
| **Multiple-Sample (Tests)** | `watsonWilliams`, `watsonWheeler`, `harrisonKanji` | `watson_williams`, `watson_wheeler`, `harrison_kanji` | `False`, `True`, `False` | Dispatches Eqs. `(11)`–`(14)`. |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Missing values & numeric coercion:** `series_to_float64` delegates to `jasp.series_to_numeric` with nulls mapped to `NaN`. Missing values are excluded per variable/level slice (`extract_group_series`) in Descriptives and One-Sample, per `(dependent, factor)` pair in One-Way ANOVA, and listwise across `(dependent, fac1, fac2)` in Harrison–Kanji (`_compute_harrison_kanji_step`), dropping unobserved factor levels while preserving remaining level order.
2. **Factor-level preservation:** `ordered_factor_levels` calls `jasp.factor_levels(series)` for Arrow `pl.Enum` and categorical/string/integer columns (preserving dataset metadata or first-seen order without alphabetical sorting); floating-point and boolean columns are sorted deterministically via `jasp.format_level_value`.
3. **Validation guardrails:**
   - Rejects non-finite or non-positive `customPeriod` (`invalid_period`), any `±Inf` values (`infinity`), and fewer than 1 valid observation per slice (`observations`).
   - One-Sample enforces $n \ge 4$ when `rao = True`, non-zero variance when `vonMisesCheck = True`, and concentration guard $|1 - \bar{R}| \ge 10^{-3}$ (`CONCENTRATION_TOLERANCE`, `check_concentration_error`) to catch wrong-period inputs; Watson's $U^2$ additionally errors if $\hat{\kappa} = +\infty$.
   - Multiple-Sample requires $\ge 2$ factor levels per factor, $\ge 1$ valid observation, non-zero variance, and $|1 - \bar{R}| \ge 10^{-3}$ per group for one-way tests; Harrison–Kanji requires $\ge 2$ observed levels per factor after listwise NA removal, $\ge 2$ observations per cell (`cells_obs`), and non-zero variance per cell (`cells_var`).
4. **D11 safety & `@jasp.step(cache="auto")` boundaries:** All displayed column/factor names decode via `data.display_name(col)`, and all node/footnote IDs use `jasp.safe_slug_id`. Analyses loop **outside** `@jasp.step` functions (`_compute_var_level_descriptives`, `_validate_one_sample_slice`, `_compute_rao_step`, `_compute_rayleigh_step`, `_compute_v_test_step`, `_compute_von_mises_step`, `_validate_factor_step`, `_compute_watson_williams_step`, `_compute_watson_wheeler_step`, `_compute_harrison_kanji_step`) passing minimal `data.select(...)` views so toggling a single test or variable reuses cached sibling steps.

---

## 4. Output Tables, Plots & Footnotes

- **`CircularStatisticsDescriptives`:**
  - `circularDescriptivesTable` (*Circular Descriptives*): transposed APA table (`casesAcrossColumns`: statistics as rows, variables or split levels with variable overtitles as columns). Footnotes note the normalized $2\pi$ period, tag original-period rows (`Mean Direction`, `Median`, `Range`) whenever `period != "pi2"`, and cite Bahde & Berens (2019) and `circular 0.4-93`.
  - `plots` (*Circular Descriptives Plots*): 320x320 square theme-free Vega-Lite v6 polar plots (`0` at 12 o'clock clockwise, cardinal labels `0`, $P/4$, $P/2$, $3P/4$, `_row_id` brushable points, optional 99-bin radial stacking with step `0.075`, optional 20-bin $\sqrt{\mathrm{count}/\max} \cdot 0.90$ rose histogram, and optional mean resultant vector arrow scaled to $0.95\bar{R}$).
- **`CircularStatisticsOneSampleTests`:**
  - `oneSampleTable` (*Uniformity Tests*): columns `Variable`, optional `Level`, `Test` (`Rao's spacing`, `Rayleigh`, `V against <testValue>`), conditional `p` / `α` / `Critical`, and `Statistic`, with `null` cells for inapplicable test columns and per-row Rao $\alpha$ footnotes.
  - `vonMisesCheckTable` (*Von Mises Assumption Check*): columns `Variable`, optional `Level`, `α`, `Critical`, `U²`, `Est. κ`, plus a cell footnote on `Est. κ` whenever $\hat{\kappa} < 1$ warning that data may be uniform.
- **`CircularStatisticsMultipleSampleTests`:**
  - `oneWayAnovaTable` (*One-way ANOVA*): `Cases`, `Test` (`Watson-Williams`, `Watson-Wheeler`), `p`, plus conditional `F`, `df1`, `df2` and `W`, `df`. Emits warnings when `equal_kappa_test` gives $p < 0.05$, when any group has $n_j < 10$ for Watson–Wheeler, or when ties trigger deterministic average ranks.
  - `twoWayAnovaTable` (*Two-way ANOVA (Harrison-Kanji Test)*): dynamically switches schema between large $\kappa$ (`Cases`, `p`, `F`, `df`, `Sum of Square`, `Mean Square`, including `Residual` row) and small $\kappa$ (`Cases`, `p`, `χ²`, `df`), with a table footnote reporting rounded $\hat{\kappa}$ and the selected regime.

---

## 5. Known Differences vs. Reference JASP R Modules & R Packages

| Area | `jaspCircular` R / `circular 0.4-93` | NEO `jasp-circular` (`stats.py`, `plots.py`) |
|---|---|---|
| **Watson–Wheeler tie breaking** | `circular::WatsonWheelerTestRad` breaks tied observations randomly (`ties.method = "random"`), making $W$ and $p$ non-deterministic on tied datasets. | Uses deterministic average midranks (`scipy.stats.rankdata(..., method="average")`) and adds an explicit footnote whenever ties are present. |
| **Rao's spacing critical value table** | Ships R `circular::rao.table` (Russell & Levitin 1995/2007). | Uses verbatim Russell & Levitin (1995) Table II rows at $n = 4$ and $n = 20$ and high-precision deterministic Dirichlet Monte Carlo quantiles (`seed = 42`, $5\times 10^4$ to $4\times 10^5$ draws; SE $\approx 0.03$ to $0.09^\circ$) for the remaining 41 sample sizes. |
| **Circular median complexity** | `circular::median.circular` evaluates candidate deviations quadratically in $n$. | Uses an exact $O(n \log n)$ doubled-array prefix-sum algorithm matching Fisher (1993) and `jaspCircular`'s `min(medians)` tie convention to machine precision. |
| **Circular distribution plots** | Rendered as static `ggplot2` polar graphics in R. | Rendered as interactive, theme-free Vega-Lite v6 specifications with `_row_id` selection tooltips and clipped geometry. |
