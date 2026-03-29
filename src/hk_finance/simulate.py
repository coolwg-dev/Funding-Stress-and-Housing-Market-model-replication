from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from .model import HousingFundingModel, ModelParams, ModelState


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_paths(cfg: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    n = int(cfg["horizon_months"])
    base = cfg.get("shocks", {})
    fed = np.zeros(n, dtype=float)
    cap = np.zeros(n, dtype=float)

    fed_sched = base.get("fed_impulse", {}) or {}
    cap_sched = base.get("capital_impulse", {}) or {}

    def apply_piecewise(arr: np.ndarray, spec: Dict[str, Any]) -> None:
        if spec.get("mode") == "constant":
            arr[:] = float(spec.get("value", 0.0))
        elif spec.get("mode") == "step":
            start = int(spec.get("start_month", 0))
            val_before = float(spec.get("before", 0.0))
            val_after = float(spec.get("after", 0.0))
            arr[:start] = val_before
            arr[start:] = val_after
        elif spec.get("mode") == "ramp":
            start = int(spec.get("start_month", 0))
            end = int(spec.get("end_month", n))
            v0 = float(spec.get("from", 0.0))
            v1 = float(spec.get("to", 0.0))
            for t in range(n):
                if t < start:
                    arr[t] = v0
                elif t >= end:
                    arr[t] = v1
                else:
                    w = (t - start) / max(end - start, 1)
                    arr[t] = v0 + w * (v1 - v0)

    apply_piecewise(fed, fed_sched)
    apply_piecewise(cap, cap_sched)
    return fed, cap


def run_single(
    config_path: Path,
    seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    cfg = load_config(config_path)
    params = ModelParams.from_dict(cfg.get("parameters", {}))
    rng = np.random.default_rng(seed)
    model = HousingFundingModel(params, rng=rng)
    n = int(cfg["horizon_months"])
    fed, cap = build_paths(cfg)
    _, hist = model.run(n, fed, cap)
    df = pd.DataFrame(hist)
    shock_df = pd.DataFrame({"t": range(n), "fed_impulse": fed, "capital_impulse": cap})
    meta = {
        "config": str(config_path),
        "seed": seed,
        "horizon_months": n,
    }
    return df, shock_df, meta


def run_monte_carlo(
    config_path: Path,
    n_runs: int,
    base_seed: int = 42,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for k in range(n_runs):
        df, _, _ = run_single(config_path, seed=base_seed + k)
        final = df.iloc[-1].to_dict()
        final["run"] = k
        rows.append(final)
    return pd.DataFrame(rows)


def save_run(
    out_dir: Path,
    history: pd.DataFrame,
    shocks: pd.DataFrame,
    meta: Dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    history.to_csv(out_dir / "history.csv", index=False)
    shocks.to_csv(out_dir / "shocks.csv", index=False)
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
