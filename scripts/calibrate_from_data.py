"""Calibrate selected model parameters from housing and HIBOR data.

This script is the CLI front-end for the lightweight calibration helpers in
``hk_finance.calibration``. It:

- ingests raw housing and HIBOR CSV/Excel files,
- builds a monthly panel using shared ETL helpers,
- estimates HIBOR mean-reversion parameters and, if available, a
  log-linear volume equation, and
- writes an updated config YAML with the calibrated parameter values.

Example usage (from repo root)
------------------------------

    python -m scripts.calibrate_from_data \
        --config configs/baseline.yaml \
        --housing-path data/raw/hk_housing_index.csv \
        --hibor-path data/raw/hkma_hibor.csv \
        --out-config configs/calibrated_baseline.yaml

Column names can be overridden if your raw files differ from the defaults
used in ``scripts.pre_model_check_housing_hibor``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml

from hk_finance import calibrate_from_housing_and_hibor

ROOT = Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Calibrate HK housing–funding model parameters from data")
    ap.add_argument("--config", required=True, help="Input config YAML (relative to repo root)")
    ap.add_argument("--housing-path", required=True, help="Path to housing price CSV/Excel (relative to repo root)")
    ap.add_argument("--hibor-path", required=True, help="Path to HIBOR CSV/Excel (relative to repo root)")

    ap.add_argument("--housing-date-col", default="period", help="Date column in housing table (default: period)")
    ap.add_argument("--housing-price-col", default="price_index", help="Price column in housing table (default: price_index)")
    ap.add_argument(
        "--housing-volume-col",
        default="volume",
        help="Optional volume column in housing table (default: volume; set to '' to disable)",
    )

    ap.add_argument("--hibor-date-col", default="Date", help="Date column in HIBOR table (default: Date)")
    ap.add_argument("--hibor-rate-col", default="HIBOR_3M", help="HIBOR rate column (default: HIBOR_3M)")

    ap.add_argument("--housing-agg", default="last", choices=["mean", "last", "sum"], help="Housing aggregation to month (default: last)")
    ap.add_argument("--hibor-agg", default="mean", choices=["mean", "last", "sum"], help="HIBOR aggregation to month (default: mean)")

    ap.add_argument("--ema-span", type=int, default=12, help="EMA span for price trend (months, default: 12)")

    # Optional richer series: delinquency, LTV, listings, transaction-level stats.
    ap.add_argument("--delinq-path", default=None, help="Optional path to delinquency CSV/Excel (relative to repo root)")
    ap.add_argument("--delinq-date-col", default="Date", help="Date column in delinquency table (default: Date)")
    ap.add_argument("--delinq-rate-col", default="delinquency_rate", help="Delinquency rate column (default: delinquency_rate)")
    ap.add_argument("--delinq-agg", default="mean", choices=["mean", "last", "sum"], help="Aggregation for delinquency to month (default: mean)")

    ap.add_argument("--ltv-path", default=None, help="Optional path to LTV CSV/Excel (relative to repo root)")
    ap.add_argument("--ltv-date-col", default="Date", help="Date column in LTV table (default: Date)")
    ap.add_argument("--ltv-col", default="avg_ltv", help="Average LTV column (default: avg_ltv)")
    ap.add_argument("--ltv-agg", default="mean", choices=["mean", "last", "sum"], help="Aggregation for LTV to month (default: mean)")

    ap.add_argument("--listings-path", default=None, help="Optional path to listings CSV/Excel (relative to repo root)")
    ap.add_argument("--listings-date-col", default="Date", help="Date column in listings table (default: Date)")
    ap.add_argument("--listings-col", default="listings", help="Listings column (default: listings)")
    ap.add_argument("--listings-agg", default="sum", choices=["mean", "last", "sum"], help="Aggregation for listings to month (default: sum)")

    ap.add_argument("--txn-path", default=None, help="Optional path to transaction-level aggregated CSV/Excel (relative to repo root)")
    ap.add_argument("--txn-date-col", default="Date", help="Date column in transaction table (default: Date)")
    ap.add_argument("--txn-count-col", default="txn_count", help="Transaction count column (default: txn_count)")
    ap.add_argument("--txn-value-col", default="txn_value", help="Transaction value column (default: txn_value)")
    ap.add_argument("--txn-agg", default="sum", choices=["mean", "last", "sum"], help="Aggregation for transaction series to month (default: sum)")

    ap.add_argument("--out-config", required=True, help="Output config YAML path (relative to repo root)")

    return ap.parse_args()


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _write_yaml(obj: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def main() -> None:
    args = _parse_args()

    config_path = ROOT / args.config
    housing_path = ROOT / args.housing_path
    hibor_path = ROOT / args.hibor_path
    out_path = ROOT / args.out_config

    housing_volume_col = args.housing_volume_col or None

    new_params, diag = calibrate_from_housing_and_hibor(
        config_path=config_path,
        housing_path=housing_path,
        hibor_path=hibor_path,
        housing_date_col=args.housing_date_col,
        housing_price_col=args.housing_price_col,
        housing_volume_col=housing_volume_col,
        hibor_date_col=args.hibor_date_col,
        hibor_rate_col=args.hibor_rate_col,
        housing_agg=args.housing_agg,
        hibor_agg=args.hibor_agg,
        ema_span=args.ema_span,
        delinq_path=(ROOT / args.delinq_path) if args.delinq_path else None,
        delinq_date_col=args.delinq_date_col,
        delinq_rate_col=args.delinq_rate_col,
        delinq_agg=args.delinq_agg,
        ltv_path=(ROOT / args.ltv_path) if args.ltv_path else None,
        ltv_date_col=args.ltv_date_col,
        ltv_col=args.ltv_col,
        ltv_agg=args.ltv_agg,
        listings_path=(ROOT / args.listings_path) if args.listings_path else None,
        listings_date_col=args.listings_date_col,
        listings_col=args.listings_col,
        listings_agg=args.listings_agg,
        txn_path=(ROOT / args.txn_path) if args.txn_path else None,
        txn_date_col=args.txn_date_col,
        txn_count_col=args.txn_count_col,
        txn_value_col=args.txn_value_col,
        txn_agg=args.txn_agg,
    )

    base_cfg = _load_yaml(config_path)
    base_cfg = dict(base_cfg or {})
    params_block = base_cfg.get("parameters", {})
    params_block.update(diag["updates"])
    base_cfg["parameters"] = params_block

    _write_yaml(base_cfg, out_path)

    print("Calibration complete.")
    print(f"Input config: {config_path}")
    print(f"Housing data: {housing_path}")
    print(f"HIBOR data:   {hibor_path}")
    print(f"Output config: {out_path}")
    print("Updated parameters:")
    for k, v in sorted(diag["updates"].items()):
        print(f"  {k}: {v:.6g}")


if __name__ == "__main__":  # pragma: no cover
    main()
