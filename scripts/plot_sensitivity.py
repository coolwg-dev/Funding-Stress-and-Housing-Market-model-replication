"""2D sensitivity heatmap: terminal price vs phi_capital and delta_h."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hk_finance.model import HousingFundingModel, ModelParams
from hk_finance.simulate import build_paths, load_config


def terminal_price(cfg_path: Path, seed: int, phi_capital: float, delta_h: float) -> float:
    cfg = load_config(cfg_path)
    params_dict = copy.deepcopy(cfg.get("parameters", {}))
    params_dict["phi_capital"] = float(phi_capital)
    params_dict["delta_h"] = float(delta_h)
    params = ModelParams.from_dict(params_dict)
    rng = np.random.default_rng(seed)
    model = HousingFundingModel(params, rng=rng)
    n = int(cfg["horizon_months"])
    fed, cap = build_paths(cfg)
    _, hist = model.run(n, fed, cap)
    return float(hist[-1]["price"])


def main() -> None:
    cfg_path = ROOT / "configs" / "baseline.yaml"
    phi_grid = np.linspace(0.15, 0.75, 18)
    delta_grid = np.linspace(0.1, 0.65, 18)
    Z = np.zeros((len(delta_grid), len(phi_grid)))
    seed = 42
    for i, dh in enumerate(delta_grid):
        for j, pc in enumerate(phi_grid):
            Z[i, j] = terminal_price(cfg_path, seed, pc, dh)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(
        Z,
        origin="lower",
        aspect="auto",
        extent=[phi_grid[0], phi_grid[-1], delta_grid[0], delta_grid[-1]],
    )
    ax.set_xlabel("phi_capital")
    ax.set_ylabel("delta_h (listings sensitivity to stress)")
    ax.set_title("Terminal price (baseline shocks, fixed seed)")
    fig.colorbar(im, ax=ax, label="price_T")
    out = ROOT / "figures" / "sensitivity_heatmap.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
