# jasp-circular (`jaspCircularNeo`)

NEO JASP Python NG port of Classic JASP [`jaspCircular`](https://github.com/jasp-stats/jaspCircular) (Circular Statistics).

## Analyses

- **CircularStatisticsDescriptives**: Valid/missing counts, mean direction, mean resultant length, circular median, standard deviation, variance, range, and theme-free Vega-Lite v6 circular distribution plots (optional stacked points, mean resultant vector, and rose histogram).
- **CircularStatisticsOneSampleTests**: Rao's spacing test, Rayleigh test, V test (modified Rayleigh test), and Watson's U² goodness-of-fit check for the von Mises distribution.
- **CircularStatisticsMultipleSampleTests**: Watson-Williams (parametric one-way ANOVA with equal-κ check), Watson-Wheeler (non-parametric one-way ANOVA), and Harrison-Kanji (two-way circular ANOVA, both κ > 2 F-test and κ ≤ 2 χ²-test regimes).

## Verification

```bash
PYTHONPATH=src ../../.venv/bin/pytest -q
```
