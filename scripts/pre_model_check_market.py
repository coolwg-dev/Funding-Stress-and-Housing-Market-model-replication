"""Pre-model check using HSI and USD/HKD market data.

This script implements the simple check described in the paper:
- Resample daily HSI levels and USD/HKD FX to monthly averages.
- Convert to monthly log returns.
- Report sample means and their correlation.
- Optionally compare to a user-specified expected correlation.
- Produce a scatter plot of monthly log returns with the correlation
  annotated, saved under ``figures/``.

Usage (from repo root, after data have been fetched into ``data/raw``):

    python -m scripts.pre_model_check_market \
        --expected-corr -0.10

If ``--expected-corr`` is omitted, only the empirical value is reported.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
FIGURES_DIR = ROOT / "figures"


@dataclass
class MonthlyReturns:
    months: pd.Series
    hsi_returns: pd.Series
    usdhkd_returns: pd.Series


def _latest_file(pattern: str) -> Path:
    matches = sorted(RAW_DIR.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No files matching {pattern!r} in {RAW_DIR}")
    return matches[-1]


def _load_yahoo_daily(path: Path) -> pd.DataFrame:
    """Load a Yahoo-style CSV exported by fetch_data.

    Current raw files in ``data/raw`` have the form:

    Price,Close,High,Low,Open,Volume
    Ticker,^HSI,^HSI,^HSI,^HSI,^HSI
    Date,,,,,
    2006-01-03,...

    We skip the first two rows so that the ``Date`` row becomes the header.
    If the layout differs slightly but still exposes a ``Date`` and at least
    one numeric price column, we fall back to using the first numeric column
    after ``Date``.
    """

    raw = pd.read_csv(path, skiprows=2)
    if "Date" not in raw.columns:
        raise ValueError(f"Unexpected Yahoo CSV format in {path}: missing Date column")

    raw["Date"] = pd.to_datetime(raw["Date"])
    # Prefer an explicit Close column if present.
    if "Close" in raw.columns:
        price_series = raw["Close"]
    else:
        # Fallback: take the first non-Date column as the price-like series.
        candidate_cols = [c for c in raw.columns if c != "Date"]
        if not candidate_cols:
            raise ValueError(f"Unexpected Yahoo CSV format in {path}: no price columns")
        price_series = raw[candidate_cols[0]]

    df = raw[["Date"]].copy()
    df["Close"] = pd.to_numeric(price_series, errors="coerce")
    return df.dropna(subset=["Close"]).sort_values("Date")


def _to_monthly_log_returns(hsi_daily: pd.DataFrame, usdhkd_daily: pd.DataFrame) -> MonthlyReturns:
    # Resample to monthly averages of levels.
    hsi_monthly = (
        hsi_daily.set_index("Date")["Close"].resample("ME").mean().rename("hsi")
    )
    usdhkd_monthly = (
        usdhkd_daily.set_index("Date")["Close"].resample("ME").mean().rename("usdhkd")
    )

    monthly = pd.concat([hsi_monthly, usdhkd_monthly], axis=1).dropna()

    # Convert to monthly log returns.
    log_levels = np.log(monthly)
    log_returns = log_levels.diff().dropna()

    return MonthlyReturns(
        months=log_returns.index.to_series().rename("month"),
        hsi_returns=log_returns["hsi"],
        usdhkd_returns=log_returns["usdhkd"],
    )


def _compute_summary(stats: MonthlyReturns) -> Tuple[float, float, float]:
    mean_hsi = float(stats.hsi_returns.mean())
    mean_usdhkd = float(stats.usdhkd_returns.mean())
    corr = float(stats.hsi_returns.corr(stats.usdhkd_returns))
    return mean_hsi, mean_usdhkd, corr


def _plot_scatter(stats: MonthlyReturns, corr: float, output_path: Path) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 4))
    plt.scatter(
        stats.hsi_returns * 100.0,
        stats.usdhkd_returns * 100.0,
        alpha=0.6,
        edgecolor="none",
    )
    plt.axhline(0.0, color="grey", linewidth=0.8, linestyle="--")
    plt.axvline(0.0, color="grey", linewidth=0.8, linestyle="--")

    plt.xlabel("HSI monthly log return (percent)")
    plt.ylabel("USD/HKD monthly log return (percent)")
    plt.title("HSI vs USD/HKD monthly log returns")

    # Annotate correlation in the top-left corner.
    plt.text(
        0.02,
        0.98,
        f"corr = {corr:.2f}",
        transform=plt.gca().transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, linewidth=0.5),
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main(expected_corr: Optional[float]) -> None:
    hsi_path = _latest_file("*_hsi_daily.csv")
    usdhkd_path = _latest_file("*_usdhkd_daily.csv")

    print(f"Using HSI file: {hsi_path}")
    print(f"Using USD/HKD file: {usdhkd_path}")

    hsi_daily = _load_yahoo_daily(hsi_path)
    usdhkd_daily = _load_yahoo_daily(usdhkd_path)

    stats = _to_monthly_log_returns(hsi_daily, usdhkd_daily)
    mean_hsi, mean_usdhkd, corr = _compute_summary(stats)

    print("\nSample period:")
    print(f"  Months: {stats.months.iloc[0].date()} ", end="")
    print(f"to {stats.months.iloc[-1].date()} ({len(stats.months)} observations)")

    print("\nEmpirical moments (monthly log returns):")
    print(f"  E[r_HSI]   ~= {mean_hsi:.4f} ({mean_hsi*100:.2f}% per month)")
    print(f"  E[r_USDHKD]~= {mean_usdhkd:.4f} ({mean_usdhkd*100:.2f}% per month)")
    print(f"  corr(r_HSI, r_USDHKD) ~= {corr:.2f}")

    if expected_corr is not None:
        print("\nExpected vs. empirical correlation:")
        print(f"  Expected corr: {expected_corr:.2f}")
        print(f"  Empirical corr: {corr:.2f}")
        print(f"  Difference: {corr - expected_corr:.2f}")

    figure_path = FIGURES_DIR / "pre_model_check_hsi_usdhkd.png"
    _plot_scatter(stats, corr, figure_path)
    print(f"\nSaved scatter plot to: {figure_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pre-model check: HSI and USD/HKD monthly log returns",
    )
    parser.add_argument(
        "--expected-corr",
        type=float,
        default=None,
        help="Optional expected correlation corr(r_HSI, r_USDHKD) for comparison.",
    )
    args = parser.parse_args()
    main(expected_corr=args.expected_corr)
