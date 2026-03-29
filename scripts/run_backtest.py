"""Backtest: compare model-implied housing returns to realised data.

This script builds a monthly housing–HIBOR panel from the raw CSVs,
restricts it to a user-specified window, simulates the model under a
given YAML config, and reports how much of the realised monthly price
change variance is explained by the model-implied price changes.

Example (from repo root):

    python scripts/run_backtest.py \
        --config configs/calibrated_baseline.yaml \
        --housing-path data/raw/hk_housing_index.csv \
        --hibor-path data/raw/hkma_hibor.csv \
        --start 2017-01 --end 2026-02 \
        --out-prefix figures/backtest_housing_calibrated_2017_2026
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Ensure we can import the local hk_finance package
import sys

sys.path.insert(0, str(ROOT / "src"))

from hk_finance.data_etl import build_housing_hibor_panel
from hk_finance.simulate import run_single


def run_backtest(
    config_path: Path,
    housing_path: Path,
    hibor_path: Path,
    start: str,
    end: str,
    out_prefix: Path,
    seed: int = 42,
) -> None:
    """Run a simple backtest and write summary + scatter plot.

    Parameters
    ----------
    config_path : Path
        YAML config file for the model (including calibrated parameters).
    housing_path, hibor_path : Path
        Raw housing index and HIBOR CSV paths.
    start, end : str
        Backtest window as YYYY-MM (inclusive).
    out_prefix : Path
        Prefix for outputs; "_scatter.png" and "_summary.csv" are appended.
    seed : int
        RNG seed for the simulation.
    """

    # 1. Build historical panel and restrict to window.
    panel = build_housing_hibor_panel(
        housing_path,
        hibor_path,
        housing_date_col="period",
        housing_price_col="price_index",
        housing_volume_col=None,
        hibor_date_col="Date",
        hibor_rate_col="HIBOR_3M",
        housing_agg="last",
        hibor_agg="mean",
        ema_span=12,
    )

    # Convert calendar months to Periods for easy range filtering.
    panel["month_period"] = panel["month"].dt.to_period("M")
    start_p = pd.Period(start, freq="M")
    end_p = pd.Period(end, freq="M")
    mask = (panel["month_period"] >= start_p) & (panel["month_period"] <= end_p)
    panel_win = panel.loc[mask].copy()

    if panel_win.empty:
        raise RuntimeError("Backtest window produced no observations; check start/end and raw data.")

    # 2. Simulate the model under the given config.
    hist, _, _ = run_single(config_path, seed=seed)

    # Use the first N months of the simulated path to match the window length.
    n_win = len(panel_win)
    if n_win + 1 > len(hist):
        raise RuntimeError(
            f"Simulation horizon ({len(hist)}) is shorter than backtest window needs ({n_win + 1}). "
            "Increase horizon_months in the config."
        )

    hist_sub = hist.iloc[: n_win + 1].copy()

    # Compute model-implied monthly log price changes.
    hist_sub["log_price"] = np.log(hist_sub["price"])
    hist_sub["price_change_model"] = hist_sub["log_price"].diff()

    # Align realised and model series on the same length, dropping the first diff.
    dP_data = panel_win["price_change"].reset_index(drop=True)
    dP_model = hist_sub["price_change_model"].iloc[1:].reset_index(drop=True)

    m = min(len(dP_data), len(dP_model))
    dP_data = dP_data.iloc[:m]
    dP_model = dP_model.iloc[:m]

    if m < 10:
        raise RuntimeError("Backtest window has fewer than 10 usable observations after alignment.")

    # 3. Compute correlation and variance explained (R^2 of best linear fit).
    corr = float(dP_data.corr(dP_model))
    r2 = float(corr ** 2)
    mean_data = float(dP_data.mean())
    std_data = float(dP_data.std(ddof=1))
    mean_model = float(dP_model.mean())
    std_model = float(dP_model.std(ddof=1))

    print("Backtest summary (monthly log price changes):")
    print(f"  Sample size: {m} months")
    print(f"  corr(data, model) ~= {corr:.3f}")
    print(f"  R^2 (variance explained) ~= {r2:.3f}")
    print(f"  mean(data)  ~= {mean_data:.4f}  (std ~= {std_data:.4f})")
    print(f"  mean(model) ~= {mean_model:.4f}  (std ~= {std_model:.4f})")

    # 4. Save a small CSV summary.
    out_prefix = ROOT / out_prefix
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    # Treat out_prefix as a stem (without extension) and append suffixes
    # manually so that callers can pass paths like "figures/backtest_...".
    summary_path = out_prefix.parent / f"{out_prefix.name}_summary.csv"
    df_out = pd.DataFrame({"dP_data": dP_data, "dP_model": dP_model})
    df_out.to_csv(summary_path, index=False)
    print(f"Wrote backtest series to {summary_path}")

    # 5. Scatter plot of model vs data.
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(dP_data * 100.0, dP_model * 100.0, alpha=0.6, edgecolor="none")
    ax.axhline(0.0, color="grey", linewidth=0.8, linestyle="--")
    ax.axvline(0.0, color="grey", linewidth=0.8, linestyle="--")
    lim = max(abs(dP_data.max()), abs(dP_data.min()), abs(dP_model.max()), abs(dP_model.min())) * 100.0
    if lim > 0:
        ax.plot([-lim, lim], [-lim, lim], color="black", linewidth=0.8, alpha=0.7, label="45° line")
    ax.set_xlabel("Realised Δlog P (percent)")
    ax.set_ylabel("Model Δlog P (percent)")
    ax.set_title(f"Backtest: model vs realised (R^2 ≈ {r2:.2f})")
    ax.legend(loc="upper left")
    fig.tight_layout()
    scatter_path = out_prefix.parent / f"{out_prefix.name}_scatter.png"
    fig.savefig(scatter_path, dpi=150)
    plt.close(fig)
    print(f"Wrote backtest scatter plot to {scatter_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest housing model against realised Hong Kong data.")
    ap.add_argument("--config", type=Path, required=True, help="Path to YAML config (e.g. configs/calibrated_baseline.yaml)")
    ap.add_argument("--housing-path", type=Path, required=True, help="Path to housing CSV (e.g. data/raw/hk_housing_index.csv)")
    ap.add_argument("--hibor-path", type=Path, required=True, help="Path to HIBOR CSV (e.g. data/raw/hkma_hibor.csv)")
    ap.add_argument("--start", type=str, required=True, help="Start of backtest window (YYYY-MM)")
    ap.add_argument("--end", type=str, required=True, help="End of backtest window (YYYY-MM)")
    ap.add_argument("--out-prefix", type=Path, required=True, help="Output prefix under figures/ for summary + plot")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for simulation")
    args = ap.parse_args()

    run_backtest(
        config_path=ROOT / args.config,
        housing_path=ROOT / args.housing_path,
        hibor_path=ROOT / args.hibor_path,
        start=args.start,
        end=args.end,
        out_prefix=args.out_prefix,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
