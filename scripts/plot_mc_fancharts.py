"""Generate Monte Carlo fan charts for price, HIBOR, and volume.

This script runs multiple stochastic simulations for a given configuration
and plots 5/50/95% bands (fan charts) over the simulation horizon.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hk_finance.model import HousingFundingModel, ModelParams
from hk_finance.simulate import build_paths, load_config


def compute_fancharts(
    config_path: Path,
    n_runs: int,
    base_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Monte Carlo and return time axis and quantiles.

    Returns (t, q_price, q_hibor, q_volume), where each q_* is an array
    of shape (3, T) with rows corresponding to the 5, 50, and 95 percentiles.
    """

    cfg = load_config(config_path)
    params = ModelParams.from_dict(cfg.get("parameters", {}))
    n_months = int(cfg["horizon_months"])

    fed_path, cap_path = build_paths(cfg)

    prices = np.empty((n_months, n_runs))
    hibors = np.empty((n_months, n_runs))
    volumes = np.empty((n_months, n_runs))

    for k in range(n_runs):
        rng = np.random.default_rng(base_seed + k)
        model = HousingFundingModel(params, rng=rng)
        _, history = model.run(n_months, fed_path, cap_path)
        for t, row in enumerate(history):
            prices[t, k] = row["price"]
            hibors[t, k] = row["hibor"]
            volumes[t, k] = row["volume"]

    qs = [0.05, 0.5, 0.95]
    q_price = np.quantile(prices, qs, axis=1)
    q_hibor = np.quantile(hibors, qs, axis=1)
    q_volume = np.quantile(volumes, qs, axis=1)

    t = np.arange(n_months)
    return t, q_price, q_hibor, q_volume


def plot_fancharts(
    t: np.ndarray,
    q_price: np.ndarray,
    q_hibor: np.ndarray,
    q_volume: np.ndarray,
    out_path: Path,
    title_suffix: str = "baseline",
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax0, ax1, ax2 = axes

    # Price fan chart
    ax0.fill_between(t, q_price[0], q_price[2], color="C0", alpha=0.2, label="5–95% band")
    ax0.plot(t, q_price[1], color="C0", label="median")
    ax0.set_ylabel("Price index")
    ax0.legend(loc="upper right")
    ax0.set_title(f"Housing–funding MVP: Monte Carlo fan charts ({title_suffix})")

    # HIBOR fan chart
    ax1.fill_between(t, q_hibor[0], q_hibor[2], color="C2", alpha=0.2, label="5–95% band")
    ax1.plot(t, q_hibor[1], color="C2", label="median")
    ax1.set_ylabel("HIBOR proxy")
    ax1.legend(loc="upper right")

    # Volume fan chart
    ax2.fill_between(t, q_volume[0], q_volume[2], color="C4", alpha=0.2, label="5–95% band")
    ax2.plot(t, q_volume[1], color="C4", label="median")
    ax2.set_ylabel("Volume index")
    ax2.set_xlabel("Month")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot Monte Carlo fan charts for HK housing–funding MVP")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "baseline.yaml")
    ap.add_argument("--n-runs", type=int, default=1000, help="Number of Monte Carlo paths")
    ap.add_argument("--seed", type=int, default=42, help="Base random seed")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "figures" / "mc_fanchart_baseline.png",
        help="Output PNG path",
    )
    ap.add_argument(
        "--title-suffix",
        type=str,
        default="baseline",
        help="Suffix for plot title (e.g. baseline / capital flight / Fed path)",
    )
    args = ap.parse_args()

    t, q_price, q_hibor, q_volume = compute_fancharts(args.config, args.n_runs, args.seed)
    plot_fancharts(t, q_price, q_hibor, q_volume, args.out, title_suffix=args.title_suffix)


if __name__ == "__main__":
    main()
