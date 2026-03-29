"""Plot a single saved run, focusing on capital-flight stress only.

This is a thin variant of plot_run.py that omits the Fed impulse line
so the capital_impulse step is visually clean in the stress_capital.png figure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=ROOT / "figures" / "last_run")
    ap.add_argument("--out", type=Path, default=ROOT / "figures" / "stress_capital.png")
    args = ap.parse_args()

    hist = pd.read_csv(args.run_dir / "history.csv")
    shocks = pd.read_csv(args.run_dir / "shocks.csv")

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax0, ax1, ax2 = axes

    ax0.plot(hist["t"], hist["price"], label="price")
    ax0.plot(hist["t"], hist["price_ema"], label="price_ema", alpha=0.7)
    ax0.set_ylabel("Index")
    ax0.legend(loc="upper right")
    ax0.set_title("Housing–funding MVP: price & EMA (capital stress)")

    ax1.plot(hist["t"], hist["hibor"], label="hibor", color="C2")
    ax1.plot(hist["t"], hist["stress"], label="stress", color="C3")
    ax1.set_ylabel("Rate / unitless")
    ax1.legend(loc="upper right")

    ax2.plot(hist["t"], hist["volume"], label="volume", color="C4")
    # Only plot the capital-flight impulse here
    ax2.plot(shocks["t"], shocks["capital_impulse"], label="capital_impulse", alpha=0.6)
    ax2.set_ylabel("Volume / shock")
    ax2.set_xlabel("Month")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
