# Robust Covariance Estimation for Portfolio Construction

Does shrinkage covariance estimation actually help out of sample — for risk
forecasting, portfolio concentration, and turnover — or does it only look
better in sample?

This project answers that question with a **pre-registered** rolling
out-of-sample experiment. The research protocol (in Chinese) was written
before any results were produced and is preserved unchanged in
[`research_protocol.md`](research_protocol.md). Estimators, sample period,
constraints, costs, metrics, and hypotheses were all fixed ex ante; negative
or insignificant findings are reported as-is.

## Method

- **Data**: Fama-French 49 Industry Portfolios, daily **value-weighted**
  returns from the [Ken French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html),
  2000-01-01 to 2025-12-31 (6,539 trading days, 49 assets, no missing values
  in sample). Raw data are downloaded by the code and never committed; see
  [`data/README.md`](data/README.md). Returns are converted from percent to
  decimals; missing codes `-99.99`/`-999` are handled explicitly.
- **Estimators**: sample covariance, Ledoit-Wolf shrinkage, and Oracle
  Approximating Shrinkage (OAS), plus a 1/N equal-weight benchmark.
- **Portfolio**: fully invested minimum-variance, long-only, single-asset cap
  of 10% (scipy SLSQP with analytic gradient; optimizer status recorded for
  every period).
- **Out-of-sample design**: 252-trading-day estimation window ending on the
  last trading day of each month; weights are implemented the next trading
  day and held, drifting buy-and-hold, until the next monthly rebalance.
  No holding-period data enters estimation. The first holding period starts
  in January 2001 (the first year is the initial estimation window), giving
  300 monthly holding periods through December 2025.
- **Costs**: 0 / 5 / 10 bps scenarios. One-way turnover is
  `0.5 * sum |target - drifted|` weights; cost = cost rate × turnover, paid
  at the rebalance. The initial formation is charged as turnover = 1.0 for
  every strategy.
- **Primary metric** (pre-registered): per holding period,
  `|log(realized variance / predicted variance)|` — a scale-free risk
  forecast error. Secondary metrics: annualized volatility, maximum
  drawdown, maximum weight, effective number of assets, Herfindahl
  concentration, number of assets at the cap, turnover, cumulative cost,
  annualized return, Sharpe ratio, and gross/net cumulative return. Return
  and Sharpe are explicitly **not** used to rank covariance estimators.
- The equal-weight benchmark has no covariance estimator; its predicted
  variance is computed with the sample covariance and labelled as such.

## Results

300 monthly holding periods (January 2001–December 2025), zero optimizer
failures. Full tables: [`outputs/tables/`](outputs/tables/) — summary by
strategy and cost, per-period records, paired tests, and daily returns.

| Strategy | Mean risk-forecast error ↓ | Median error | Ann. volatility | Max drawdown | Effective assets | Mean turnover | Ann. return (net, 5 bps) | Sharpe (net, 5 bps) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sample covariance | 0.6918 | 0.5619 | 14.13% | −43.50% | 11.5 | 8.26% | 9.38% | 0.706 |
| Ledoit-Wolf | **0.6870** | 0.5706 | 14.12% | −43.58% | 11.7 | 8.17% | 9.40% | 0.707 |
| OAS | 0.6889 | 0.5646 | 14.12% | −43.54% | 11.6 | 8.19% | 9.39% | 0.706 |
| Equal weight (1/N) | 0.7150 | 0.6223 | 19.60% | −57.33% | 49.0 | 2.02% | 10.20% | 0.594 |

Volatility/drawdown are net of 5 bps; 0 and 10 bps scenarios are in the
summary CSV (at 10 bps, cumulative costs over 25 years are ≈2.5% for the
minimum-variance strategies and 0.6% for equal weight, and no conclusion
changes). Mean shrinkage intensity is small — 2.9% for Ledoit-Wolf and 1.8%
for OAS — because a 252-day window for 49 assets (T/N ≈ 5.1) is already
moderately informative. That is the main reason all estimator differences
below are small.

### Hypotheses (pre-registered; paired tests over the 300 periods)

- **H1 (Ledoit-Wolf risk-forecast error < sample): supported, small effect.**
  Mean paired difference −0.0048 (−0.7% relative), Wilcoxon p = 0.0029,
  paired t p = 0.0002, Cohen's dz = −0.22; Ledoit-Wolf is better in 62.3% of
  periods. Note the *unpaired* median error is slightly higher for
  Ledoit-Wolf (0.5706 vs 0.5619) even though the paired median difference is
  −0.0145 — the improvement is consistent period-by-period but tiny relative
  to the level of forecast error (≈0.69, i.e. realized variance typically
  differs from predicted by a factor of about e^0.69 ≈ 2).
- **H2 (OAS < sample): supported, smaller still.** Mean paired difference
  −0.0029 (−0.4%), Wilcoxon p = 0.026, paired t p = 0.0008, dz = −0.19;
  better in 62.0% of periods.
- **H3 (shrinkage weights more dispersed): supported directionally, negligible
  economically.** Effective assets rise from 11.51 (sample) to 11.66
  (Ledoit-Wolf) and 11.60 (OAS); concentration falls in 97%/96% of periods
  (p < 10⁻⁴⁹). But minimum-variance portfolios remain concentrated — about
  6.4–6.7 assets sit at the 10% cap on average — far from the equal-weight
  benchmark's 49 effective assets.
- **H4 (shrinkage turnover < sample): supported, small.** Mean one-way
  turnover 8.17% (Ledoit-Wolf) and 8.19% (OAS) vs 8.26% (sample); paired
  differences −0.09pp (Wilcoxon p = 0.0044) and −0.07pp (p = 0.0031).
- **H5 (better risk forecasts need not mean higher returns): consistent.**
  Return differences among estimators are negligible (9.38–9.40% p.a. net of
  5 bps). Equal weight earns more (10.20% p.a.) with far higher volatility
  (19.60% vs ≈14.1%) and drawdown (−57.3% vs ≈−43.5%); minimum-variance
  portfolios trade return for risk reduction, as designed.

**Honest bottom line:** in this universe and window length, shrinkage helps
in the direction theory predicts, consistently across periods, but the
magnitudes are small because optimal shrinkage is only ~2–3%. The larger
effect is minimum-variance construction itself versus equal weighting
(volatility 14.1% vs 19.6%), bought with concentration (≈11.6 effective
assets) and roughly 4× the turnover. Anyone expecting shrinkage to transform
portfolio outcomes at T/N ≈ 5 will be disappointed; the value here is a
clean, pre-registered measurement of how small the effect actually is.

Figures (cumulative wealth and drawdown; risk-forecast error; turnover and
concentration) are generated into `outputs/figures/` by the run command
below. The PNG files live in the local results directory and are not part of
the text-only repository push, so they are described here rather than embedded.

The three minimum-variance lines nearly overlap in the wealth chart — that
overlap *is* the finding, not a plotting error.

## Reproducing

Requires Python 3.12.

```bash
python -m venv .venv
.venv/bin/pip install -e . pytest   # or: pip install matplotlib numpy pandas pyyaml scikit-learn scipy
PYTHONPATH=src .venv/bin/python -m robust_covariance.run --config configs/mvp.yaml
PYTHONPATH=src .venv/bin/python -m pytest -q
```

The run downloads the official data file into `data/raw/` if it is missing,
then writes tables, figures, and `outputs/run_metadata.json` (data vintage
hash, sample, period counts). A `--synthetic` flag runs the identical
pipeline on clearly-labelled synthetic data for environments where the
download is unreachable; synthetic outputs are prefixed `synthetic_` and must
never be cited as empirical evidence.

## Repository layout

```
configs/mvp.yaml            experiment configuration (mirrors the protocol)
research_protocol.md        pre-registered protocol (Chinese, unchanged)
src/robust_covariance/
  data.py                   official download + section-aware parsing
  estimators.py             sample / Ledoit-Wolf / OAS covariance
  optimize.py               constrained minimum-variance solver
  metrics.py                drift, turnover, costs, risk/return metrics
  backtest.py               rolling out-of-sample engine (no look-ahead)
  report.py                 summary tables, paired tests, figures
  run.py                    CLI entry point
tests/                      pytest suite (incl. a no-look-ahead test)
outputs/                    generated tables, figures, run metadata
data/                       local raw data only (git-ignored)
```

## Limitations

- Industry portfolios are not directly tradable assets; results validate the
  estimation methodology, not a live strategy. Confirmation on tradable
  universes (with survivorship and liquidity handling) is future work.
- Minimum-variance portfolios ignore expected returns by design; return and
  Sharpe comparisons across estimators are therefore secondary.
- Transaction costs are a simple proportional model (no market impact,
  spreads, or taxes), and the 10% cap binds differently across estimators.
- The primary metric compares predicted variance with variance realized over
  roughly one month, which is itself a noisy estimate; paired tests across
  300 periods are reported to keep that uncertainty visible.

## Disclaimer

For research and education only. Nothing here is investment advice.
Data are courtesy of the Ken French Data Library; please cite it when using
the data. Estimator implementations use scikit-learn; optimization uses
scipy. Third-party code is not claimed as original work.

## License

MIT — see [`LICENSE`](LICENSE).
