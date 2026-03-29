"""Generate historical back-test time-series plots for prices and volume.

This script drives the housing block of the model using the realised HIBOR
path as an exogenous input and overlays the resulting model-implied price
index and volume index on the RVD housing price index.

It is intended to reproduce the time-series figures used in the paper
(e.g. backtest_housing_2017_2026.png and backtest_housing_2004_2012.png),
while respecting the current model parameters, including any configured
price and volume floors or inertia.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Ensure local package import
import sys

sys.path.insert(0, str(ROOT / "src"))

from hk_finance.data_etl import build_housing_hibor_panel, load_series_table, to_monthly, merge_on_month
from hk_finance.model import HousingFundingModel, ModelParams, ModelState
from hk_finance.simulate import load_config


def _step_with_exogenous_hibor(model: HousingFundingModel, prev: ModelState, hibor_t: float) -> ModelState:
    """Single-period state update using an exogenous HIBOR level.

    This mirrors ``HousingFundingModel.step`` but replaces the internal
    HIBOR mean-reversion step with a provided realised rate ``hibor_t``.
    The rest of the state (stress, listings, price, volume) evolves using
    the model's usual equations, including any price/volume floors and
    volume inertia.
    """

    p = model.p
    i_t = float(hibor_t)

    price_ema = (1.0 - p.ema_lambda) * prev.price_ema + p.ema_lambda * prev.price
    h_t = model.step_stress(i_t, prev.price, price_ema)
    s_t = model.step_listings(prev, h_t)
    p_t = model.step_price(prev, s_t, i_t, h_t)
    new_ema = (1.0 - p.ema_lambda) * price_ema + p.ema_lambda * p_t

    # Provide previous realised volume to the model so that any volume
    # inertia is applied consistently.
    model._prev_volume = prev.volume
    v_t = model.step_volume(p_t, new_ema, i_t, h_t)

    delinquency_t = model.compute_delinquency(h_t)
    avg_ltv_t = model.compute_avg_ltv(h_t)
    txn_count_t = v_t
    txn_value_t = v_t * p_t

    return ModelState(
        price=float(p_t),
        listings=float(s_t),
        hibor=float(i_t),
        stress=float(h_t),
        volume=float(v_t),
        price_ema=float(new_ema),
        delinquency=float(delinquency_t),
        avg_ltv=float(avg_ltv_t),
        txn_count=float(txn_count_t),
        txn_value=float(txn_value_t),
    )


def run_backtest_timeseries(
    config_path: Path,
    housing_path: Path,
    hibor_path: Path,
    start: str,
    end: str,
    out_path: Path,
    txn_path: Path | None = None,
    seed: int = 42,
) -> None:
    """Run a historical back-test and write a price/volume time-series PNG.

    Parameters
    ----------
    config_path : Path
        YAML config file for the model (parameters block is used).
    housing_path, hibor_path : Path
        Raw housing index and HIBOR CSV paths.
    start, end : str
        Backtest window as YYYY-MM (inclusive).
    out_path : Path
        Output PNG path under figures/.
    seed : int
        RNG seed for the simulation (used for price/volume noise).
    """

    # Build monthly housing–HIBOR panel and restrict to window.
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

    # Optionally merge an empirical transaction-volume series so the
    # bottom panel can overlay actual volume on the model-implied index.
    if txn_path is not None:
        df_txn = load_series_table(txn_path, date_col="month")
        if "txn_count" in df_txn.columns:
            m_txn = to_monthly(df_txn, date_col="month", value_cols=["txn_count"], how="sum")
            panel = merge_on_month(panel, m_txn)

    panel["month_period"] = panel["month"].dt.to_period("M")
    start_p = pd.Period(start, freq="M")
    end_p = pd.Period(end, freq="M")
    mask = (panel["month_period"] >= start_p) & (panel["month_period"] <= end_p)
    panel_win = panel.loc[mask].copy()

    if panel_win.empty:
        raise RuntimeError("Backtest window produced no observations; check start/end and raw data.")

    # Load model parameters from config and construct model.
    cfg = load_config(config_path)
    base_params = ModelParams.from_dict(cfg.get("parameters", {}))
    model = HousingFundingModel(base_params)

    # Normalise the realised RVD price index to start at 100.
    rvd_price = panel_win["price"].to_numpy()
    rvd_index = 100.0 * rvd_price / float(rvd_price[0])

    hibor_series = panel_win["hibor"].to_numpy()

    # Initialise model state: start with price index 100 and first realised
    # HIBOR level, and recompute dependent observables.
    state = model.initial_state()
    state.price = 100.0
    state.price_ema = 100.0
    state.hibor = float(hibor_series[0])
    state.stress = model.step_stress(state.hibor, state.price, state.price_ema)
    state.volume = model.step_volume(state.price, state.price_ema, state.hibor, state.stress)
    state.delinquency = model.compute_delinquency(state.stress)
    state.avg_ltv = model.compute_avg_ltv(state.stress)
    state.txn_count = state.volume
    state.txn_value = state.volume * state.price

    model_hist = []
    for i, hibor_t in enumerate(hibor_series):
        if i == 0:
            model_hist.append({"price": state.price, "volume": state.volume})
            continue
        state = _step_with_exogenous_hibor(model, state, float(hibor_t))
        model_hist.append({"price": state.price, "volume": state.volume})

    model_df = pd.DataFrame(model_hist, index=panel_win["month"].iloc[: len(model_hist)]).reset_index(drop=True)

    # Re-base model price and volume to 100 at the start of the window for
    # comparability with the RVD series used in the paper.
    model_price_index = 100.0 * model_df["price"].to_numpy() / float(model_df["price"].iloc[0])
    model_volume_index = 100.0 * model_df["volume"].to_numpy() / float(model_df["volume"].iloc[0])

    months = panel_win["month"].to_numpy()

    # Plot: top panel = RVD vs model price index; bottom panel = model volume index.
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax_top.plot(months, rvd_index, label="RVD housing index (normalised)", color="black")
    ax_top.plot(months, model_price_index, label="Model price (back-test)", color="C0")
    ax_top.set_ylabel("Index (start=100)")
    ax_top.legend(loc="upper left")

    # If an empirical transaction series is available, overlay it.
    if "txn_count" in panel_win.columns and not panel_win["txn_count"].isna().all():
        txn_counts = panel_win["txn_count"].to_numpy()
        if txn_counts[0] > 0.0:
            txn_index = 100.0 * txn_counts / float(txn_counts[0])
            ax_bot.plot(months, txn_index, label="RVD transactions (index)", color="black", alpha=0.7)
    ax_bot.plot(months, model_volume_index, label="Model volume (index)", color="C1")
    ax_bot.set_ylabel("Volume index (start=100)")
    ax_bot.set_xlabel("Month")
    ax_bot.legend(loc="upper left")

    fig.tight_layout()
    out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Historical back-test price/volume time-series plot")
    ap.add_argument("--config", type=Path, required=True, help="Path to YAML config (e.g. configs/calibrated_baseline_returns.yaml)")
    ap.add_argument("--housing-path", type=Path, required=True, help="Path to housing CSV (e.g. data/raw/hk_housing_index.csv)")
    ap.add_argument("--hibor-path", type=Path, required=True, help="Path to HIBOR CSV (e.g. data/raw/hkma_hibor.csv)")
    ap.add_argument("--start", type=str, required=True, help="Start of backtest window (YYYY-MM)")
    ap.add_argument("--end", type=str, required=True, help="End of backtest window (YYYY-MM)")
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output PNG path under figures/ (e.g. figures/backtest_housing_2017_2026.png)",
    )
    ap.add_argument("--txn-path", type=Path, default=None, help="Optional path to domestic transactions CSV (e.g. data/raw/hk_transactions_domestic.csv)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (currently only used for completeness)")
    args = ap.parse_args()

    run_backtest_timeseries(
        config_path=ROOT / args.config,
        housing_path=ROOT / args.housing_path,
        hibor_path=ROOT / args.hibor_path,
        start=args.start,
        end=args.end,
        out_path=args.out,
        txn_path=(ROOT / args.txn_path) if args.txn_path is not None else None,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
