"""Run baseline or stress simulation from a YAML config."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hk_finance.simulate import run_monte_carlo, run_single, save_run


def main() -> None:
    p = argparse.ArgumentParser(description="Run HK housing–funding MVP simulation")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "baseline.yaml")
    p.add_argument("--out", type=Path, default=ROOT / "figures" / "last_run")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mc", type=int, default=0, help="If >0, run Monte Carlo with this many paths")
    p.add_argument("--mc-out", type=Path, default=ROOT / "figures" / "mc_summary.csv")
    args = p.parse_args()

    if args.mc and args.mc > 0:
        df_mc = run_monte_carlo(args.config, n_runs=args.mc, base_seed=args.seed)
        args.mc_out.parent.mkdir(parents=True, exist_ok=True)
        df_mc.to_csv(args.mc_out, index=False)
        print(f"Wrote Monte Carlo summary: {args.mc_out} ({len(df_mc)} runs)")
    hist, shocks, meta = run_single(args.config, seed=args.seed)
    meta["config"] = str(args.config.resolve())
    save_run(args.out, hist, shocks, meta)
    print(f"Wrote run to {args.out}")


if __name__ == "__main__":
    main()
