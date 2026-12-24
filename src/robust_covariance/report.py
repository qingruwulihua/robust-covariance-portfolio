"""Summary tables, paired tests, and figures."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .backtest import BacktestResult
from .metrics import (
    annualized_return,
    annualized_volatility,
    max_drawdown,
    sharpe_ratio,
    transaction_cost,
)

STRATEGY_LABELS = {
    "sample": "Sample covariance",
    "ledoit_wolf": "Ledoit-Wolf",
    "oas": "OAS",
    "equal_weight": "Equal weight (1/N)",
}


def summarize(result: BacktestResult, cost_bps_list: tuple[int, ...]) -> pd.DataFrame:
    """One row per strategy x cost scenario with all protocol metrics."""
    rows: list[dict] = []
    for strategy, group in result.periods.groupby("strategy", sort=False):
        ok = group[group["optimizer_success"]]
        gross = result.daily_gross[strategy].dropna().to_numpy()
        for bps in cost_bps_list:
            net = result.daily_net[bps][strategy].dropna().to_numpy()
            cumulative_cost = float(
                sum(transaction_cost(t, bps) for t in ok["turnover"])
            )
            rows.append(
                {
                    "strategy": strategy,
                    "cost_bps": bps,
                    "n_periods": len(group),
                    "n_failed_periods": int(len(group) - len(ok)),
                    "mean_abs_log_variance_error": float(
                        ok["abs_log_variance_error"].mean()
                    ),
                    "median_abs_log_variance_error": float(
                        ok["abs_log_variance_error"].median()
                    ),
                    "annualized_volatility_net": annualized_volatility(net),
                    "max_drawdown_net": max_drawdown(net),
                    "mean_max_weight": float(ok["max_weight"].mean()),
                    "mean_effective_assets": float(ok["effective_assets"].mean()),
                    "mean_concentration_hhi": float(ok["concentration"].mean()),
                    "mean_n_at_cap": float(ok["n_at_cap"].mean()),
                    "mean_turnover": float(ok["turnover"].mean()),
                    "cumulative_cost": cumulative_cost,
                    "annualized_return_net": annualized_return(net),
                    "sharpe_net": sharpe_ratio(net),
                    "cumulative_return_gross": float(np.prod(1.0 + gross) - 1.0),
                    "cumulative_return_net": float(np.prod(1.0 + net) - 1.0),
                    "mean_shrinkage": float(ok["shrinkage"].mean())
                    if ok["shrinkage"].notna().any()
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def paired_comparison(
    periods: pd.DataFrame, strategy: str, baseline: str, column: str
) -> dict:
    """Paired comparison of a per-period metric vs the baseline strategy."""
    wide = periods.pivot_table(
        index="decision_date", columns="strategy", values=column, aggfunc="first"
    )
    pair = wide[[strategy, baseline]].dropna()
    diff = (pair[strategy] - pair[baseline]).to_numpy()
    n = len(diff)
    if n < 3 or np.all(diff == 0):
        return {
            "strategy": strategy,
            "baseline": baseline,
            "metric": column,
            "n_pairs": n,
            "mean_diff": float(np.mean(diff)) if n else np.nan,
            "median_diff": float(np.median(diff)) if n else np.nan,
            "cohen_dz": np.nan,
            "wilcoxon_p": np.nan,
            "paired_t_p": np.nan,
            "share_periods_better": np.nan,
        }
    wilcoxon = stats.wilcoxon(diff, alternative="two-sided")
    ttest = stats.ttest_rel(pair[strategy], pair[baseline])
    return {
        "strategy": strategy,
        "baseline": baseline,
        "metric": column,
        "n_pairs": n,
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "cohen_dz": float(np.mean(diff) / np.std(diff, ddof=1)),
        "wilcoxon_p": float(wilcoxon.pvalue),
        "paired_t_p": float(ttest.pvalue),
        # Lower is better for error/turnover/concentration; higher is better
        # for effective_assets.
        "share_periods_better": float(
            np.mean(diff > 0) if column == "effective_assets" else np.mean(diff < 0)
        ),
    }


def hypothesis_tests(periods: pd.DataFrame) -> pd.DataFrame:
    """Paired tests for H1-H4 (H5 is interpretive, not a test)."""
    rows = []
    for strategy in ("ledoit_wolf", "oas"):
        rows.append(
            paired_comparison(periods, strategy, "sample", "abs_log_variance_error")
        )
        rows.append(paired_comparison(periods, strategy, "sample", "turnover"))
        rows.append(paired_comparison(periods, strategy, "sample", "concentration"))
        rows.append(paired_comparison(periods, strategy, "sample", "effective_assets"))
    return pd.DataFrame(rows)


def make_figures(result: BacktestResult, figures_dir) -> list:
    """Create the report figures; returns the list of written paths."""
    import matplotlib

    matplotlib.use("Agg")
    from pathlib import Path

    import matplotlib.pyplot as plt

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    written = []

    # Figure 1: cumulative wealth (net of 5 bps) and drawdown.
    net = result.daily_net[5]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for strategy in net.columns:
        series = net[strategy].dropna()
        wealth = (1.0 + series).cumprod()
        axes[0].plot(wealth.index, wealth.values, label=STRATEGY_LABELS[strategy])
        drawdown = wealth / wealth.cummax() - 1.0
        axes[1].plot(drawdown.index, drawdown.values * 100)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Cumulative wealth (log scale)")
    axes[0].set_title("Out-of-sample cumulative wealth, net of 5 bps costs")
    axes[0].legend(ncol=2, fontsize=9)
    axes[0].grid(alpha=0.3)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    path = figures_dir / "cumulative_wealth_and_drawdown.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    # Figure 2: primary metric, 12-period rolling mean by decision date.
    periods = result.periods
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for strategy, group in periods.groupby("strategy", sort=False):
        group = group.sort_values("decision_date")
        rolling = group["abs_log_variance_error"].rolling(12).mean()
        ax.plot(
            group["decision_date"],
            rolling,
            label=STRATEGY_LABELS[strategy],
        )
    ax.set_ylabel("|log(realized var / predicted var)|")
    ax.set_title("Risk-forecast error (primary metric), 12-period rolling mean")
    ax.legend(ncol=2, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = figures_dir / "risk_forecast_error.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    # Figure 3: turnover and effective number of assets (means).
    summary = (
        periods[periods["optimizer_success"]]
        .groupby("strategy")
        .mean(numeric_only=True)
    )
    order = [s for s in STRATEGY_LABELS if s in summary.index]
    labels = [STRATEGY_LABELS[s] for s in order]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(labels, summary.loc[order, "turnover"] * 100)
    axes[0].set_ylabel("Mean one-way turnover (%)")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(labels, summary.loc[order, "effective_assets"])
    axes[1].set_ylabel("Mean effective number of assets")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = figures_dir / "turnover_and_concentration.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)
    return written
