"""Command-line entry point.

Examples
--------
Real data (downloads the official Ken French file if needed)::

    python -m robust_covariance.run --config configs/mvp.yaml

Synthetic demo (only when the official download is unreachable; every output
is labelled SYNTHETIC and must not be cited as empirical evidence)::

    python -m robust_covariance.run --config configs/mvp.yaml --synthetic
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd
import yaml

from .backtest import run_backtest
from .data import (
    FF49_DAILY_URL,
    download_ff49,
    load_returns,
    make_synthetic_returns,
    sha256_of,
)
from .report import hypothesis_tests, make_figures, summarize


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use clearly-labelled synthetic data instead of the official file",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading if the raw file is missing",
    )
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    data_cfg = config["data"]
    backtest_cfg = config["backtest"]
    costs = tuple(int(b) for b in config["transaction_costs"]["basis_points"])
    output_dir = Path(args.output_dir)
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)

    metadata: dict = {
        "run_date": dt.date.today().isoformat(),
        "config": args.config,
        "synthetic": bool(args.synthetic),
    }

    if args.synthetic:
        print("WARNING: SYNTHETIC data demo - not empirical evidence.")
        returns = make_synthetic_returns(seed=int(config["project"]["random_seed"]))
        metadata.update(
            data_source="SYNTHETIC (generated in-repo, seed from config)",
            sample_start=str(returns.index.min().date()),
            sample_end=str(returns.index.max().date()),
            n_observations=len(returns),
            n_assets=int(returns.shape[1]),
        )
    else:
        raw_path = Path(
            data_cfg.get("raw_path", "data/raw/49_Industry_Portfolios_Daily_CSV.zip")
        )
        if not raw_path.exists():
            if args.no_download:
                raise FileNotFoundError(
                    f"{raw_path} missing and --no-download was given. "
                    f"Download it from {FF49_DAILY_URL} or rerun without the flag."
                )
            print(f"Downloading official data from {FF49_DAILY_URL} ...")
            download_ff49(raw_path)
            metadata["download_date"] = dt.date.today().isoformat()
        returns = load_returns(
            raw_path,
            start_date=str(data_cfg["start_date"]),
            end_date=str(data_cfg["end_date"]),
        )
        metadata.update(
            data_source=(
                "Ken French Data Library, 49 Industry Portfolios, "
                "Average Value Weighted Returns -- Daily"
            ),
            data_url=FF49_DAILY_URL,
            raw_file=str(raw_path),
            raw_file_sha256=sha256_of(raw_path),
            raw_file_mtime=dt.datetime.fromtimestamp(
                raw_path.stat().st_mtime
            ).isoformat(timespec="seconds"),
            sample_start=str(returns.index.min().date()),
            sample_end=str(returns.index.max().date()),
            n_observations=len(returns),
            n_assets=int(returns.shape[1]),
            n_missing_values=int(returns.isna().sum().sum()),
        )

    result = run_backtest(
        returns,
        estimation_window=int(backtest_cfg["estimation_window"]),
        max_weight=float(config["portfolio"]["maximum_weight"]),
        cost_bps_list=costs,
    )
    summary = summarize(result, costs)
    tests = hypothesis_tests(result.periods)

    prefix = "synthetic_" if args.synthetic else ""
    summary.to_csv(
        tables_dir / f"{prefix}summary_by_strategy_and_cost.csv", index=False
    )
    result.periods.to_csv(tables_dir / f"{prefix}period_records.csv", index=False)
    tests.to_csv(tables_dir / f"{prefix}paired_tests.csv", index=False)
    daily = result.daily_gross.add_suffix("_gross")
    for bps in costs:
        daily = daily.join(result.daily_net[bps].add_suffix(f"_net_{bps}bps"))
    daily.to_csv(tables_dir / f"{prefix}daily_returns.csv")

    figures = make_figures(result, figures_dir)
    if args.synthetic:
        for figure in figures:
            figure.rename(figure.with_name(f"synthetic_{figure.name}"))

    metadata.update(
        n_holding_periods_per_strategy=int(
            result.periods.groupby("strategy").size().iloc[0]
        ),
        n_failed_periods=int((~result.periods["optimizer_success"]).sum()),
        first_decision_date=str(result.periods["decision_date"].min().date()),
        last_holding_end=str(result.periods["holding_end"].max().date()),
    )
    with open(output_dir / f"{prefix}run_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    pd.set_option("display.width", 200)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(summary.to_string(index=False))
    print(tests.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
