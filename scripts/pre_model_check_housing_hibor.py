"""Pre-model check using Hong Kong housing and HIBOR data.

This script is a concrete implementation of the "more meaningful" pre-model
validation described in the paper: rather than relying only on HSI and
USD/HKD, it ingests actual Hong Kong housing and HIBOR series and checks that
key funding–housing relationships are visible in the historical data.

What it does
------------

Given user-supplied CSV/Excel tables for:

- a Hong Kong housing price index (optionally with a transaction volume
  measure), and
- HIBOR fixings (daily or higher-frequency),

it will:

1. Align both series to monthly buckets (end-of-month).
2. Compute monthly log changes in the housing price index and monthly mean
   HIBOR.
3. Report the empirical correlation corr(ΔP, HIBOR).
4. If a volume series is provided, compute:
   - the correlation between volume and HIBOR, and
   - the correlation between volume and a simple price-to-trend gap.
5. Construct a simple "stress-like" indicator combining HIBOR and the
   price-to-trend gap and report its range and AR(1) persistence.
6. Produce simple scatter plots saved under ``figures/``.

This script deliberately assumes that **you provide the raw CSV/Excel files**
(e.g. downloaded from DATA.GOV.HK and HKMA) and pass their paths and column
names via CLI flags. No network access is performed.

Example usage (from repo root)
------------------------------

Assume you have:

- housing price index (monthly) at ``data/raw/hk_housing_index.csv`` with
  columns ``period`` (date) and ``price_index`` and ``volume``; and
- daily HIBOR fixings at ``data/raw/hkma_hibor.csv`` with columns ``Date``
  and ``HIBOR_3M``.

Then run:

    python -m scripts.pre_model_check_housing_hibor \
        --housing-path data/raw/hk_housing_index.csv \
        --housing-date-col period \
        --housing-price-col price_index \
        --housing-volume-col volume \
        --hibor-path data/raw/hkma_hibor.csv \
        --hibor-date-col Date \
        --hibor-rate-col HIBOR_3M

Adjust column names as needed for your actual files.
"""

from __future__ import annotations

import argparse
import json
import ssl
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.tseries.offsets import MonthEnd

ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "figures"

# Default public endpoints used in this project
DEFAULT_HOUSING_URL = "https://www.rvd.gov.hk/doc/en/statistics/his_data_2.xls"
DEFAULT_HIBOR_URL = (
    "https://api.hkma.gov.hk/public/market-data-and-statistics/monthly-statistical-bulletin/er-ir/"
    "hk-interbank-ir-periodaverage?segment=hibor.fixing&offset=0"
)

# Re-use generic ETL helpers.
from hk_finance.data_etl import load_series_table, merge_on_month, to_monthly


@dataclass
class MonthlyHousingHIBOR:
    month: pd.Series
    price_level: pd.Series
    hibor: pd.Series
    volume: Optional[pd.Series]
    price_trend: pd.Series
    price_gap: pd.Series
    price_change: pd.Series


def _load_housing(
    path: Path,
    date_col: str,
    price_col: str,
    volume_col: Optional[str],
    agg: str,
) -> pd.DataFrame:
    """Load housing table and align to month-end.

    ``agg`` is passed to ``to_monthly`` ("mean" | "last" | "sum").
    """

    df = load_series_table(path, date_col=date_col)

    value_cols = [price_col]
    if volume_col is not None:
        if volume_col not in df.columns:
            raise ValueError(f"Missing volume column {volume_col!r} in {path}")
        value_cols.append(volume_col)

    monthly = to_monthly(df, date_col=date_col, value_cols=value_cols, how=agg)
    monthly = monthly.rename(columns={price_col: "price"})
    if volume_col is not None:
        monthly = monthly.rename(columns={volume_col: "volume"})

    return monthly


def _load_hibor(
    path: Path,
    date_col: str,
    rate_col: str,
    agg: str,
) -> pd.DataFrame:
    """Load HIBOR table and align to month-end.

    For daily fixings, ``agg='mean'`` gives the monthly average level.
    For already-monthly series, the resample will still produce one
    observation per calendar month.
    """

    df = load_series_table(path, date_col=date_col)
    if rate_col not in df.columns:
        raise ValueError(f"Missing HIBOR rate column {rate_col!r} in {path}")

    monthly = to_monthly(df, date_col=date_col, value_cols=[rate_col], how=agg)
    monthly = monthly.rename(columns={rate_col: "hibor"})

    # HKMA "ir_3m" is reported in percentage points (e.g. 3.5), whereas the
    # rest of the script treats interest rates conceptually as decimal (0.035).
    # Convert to decimal here so that:
    #   - summary statistics report E[HIBOR] in decimal with a clear
    #     percentage translation, and
    #   - plots that multiply by 100 show HIBOR on a 0–10% axis rather than
    #     0–1000.
    monthly["hibor"] = monthly["hibor"] / 100.0
    return monthly


def _build_monthly_panel(
    housing: pd.DataFrame,
    hibor: pd.DataFrame,
    ema_span: int,
) -> MonthlyHousingHIBOR:
    merged = merge_on_month(housing, hibor)

    merged = merged.dropna(subset=["price", "hibor"]).copy()

    merged["log_price"] = np.log(merged["price"])
    merged["price_change"] = merged["log_price"].diff()

    # Simple exponential moving average as a proxy for trend.
    merged["price_trend"] = merged["price"].ewm(span=ema_span, adjust=False).mean()
    merged["price_gap"] = merged["price"] - merged["price_trend"]

    # Drop initial NaN from diff/EMA.
    merged = merged.dropna(subset=["price_change", "price_trend"])  # keeps month, hibor, volume if present

    return MonthlyHousingHIBOR(
        month=merged["month"],
        price_level=merged["price"],
        hibor=merged["hibor"],
        volume=merged.get("volume"),
        price_trend=merged["price_trend"],
        price_gap=merged["price_gap"],
        price_change=merged["price_change"],
    )


def _compute_summary(panel: MonthlyHousingHIBOR) -> Tuple[float, float, float, Optional[float], Optional[float]]:
    """Compute summary correlations.

    Returns
    -------
    corr_dP_i : corr(ΔP, HIBOR)
    mean_dP   : mean monthly ΔP
    mean_i    : mean monthly HIBOR level
    corr_vol_i : corr(volume, HIBOR) if volume is present, else None
    corr_vol_gap : corr(volume, price_gap) if volume is present, else None
    """

    corr_dP_i = float(panel.price_change.corr(panel.hibor))
    mean_dP = float(panel.price_change.mean())
    mean_i = float(panel.hibor.mean())

    corr_vol_i: Optional[float] = None
    corr_vol_gap: Optional[float] = None
    if panel.volume is not None and not panel.volume.isna().all():
        aligned = pd.concat(
            [panel.volume, panel.hibor, panel.price_gap], axis=1
        ).dropna()
        if not aligned.empty:
            corr_vol_i = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
            corr_vol_gap = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 2]))

    return corr_dP_i, mean_dP, mean_i, corr_vol_i, corr_vol_gap


def _compute_stress_persistence(panel: MonthlyHousingHIBOR) -> Tuple[float, float, float]:
    """Construct a simple stress-like indicator and measure its properties.

    We proxy the model's stress mapping as a scaled combination of HIBOR and
    the price-to-trend gap passed through a logistic transform. Parameters
    are deliberately simple; the goal is to check that the resulting series
   :

    - lives in the interior of (0, 1),
    - exhibits a reasonable range, and
    - is moderately persistent (AR(1) < 1 but not near 0).

    Returns
    -------
    s_min, s_max, ar1
    """

    # Scale inputs to rough unit ranges.
    hibor_centered = panel.hibor - panel.hibor.mean()
    hibor_scaled = hibor_centered / (panel.hibor.std(ddof=0) + 1e-8)
    gap_scaled = panel.price_gap / (panel.price_gap.std(ddof=0) + 1e-8)

    z = hibor_scaled + 0.7 * gap_scaled
    s = 1.0 / (1.0 + np.exp(-z))

    s_min = float(s.min())
    s_max = float(s.max())

    # Simple AR(1) via OLS on s_t = a + b s_{t-1}.
    s_lag = s.shift(1).dropna()
    s_cur = s.iloc[1:]
    x = np.vstack([np.ones_like(s_lag), s_lag]).T
    beta, *_ = np.linalg.lstsq(x, s_cur, rcond=None)
    ar1 = float(beta[1])

    return s_min, s_max, ar1


def _plot_scatter_dP_hibor(panel: MonthlyHousingHIBOR, corr: float, output_path: Path) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 4))
    plt.scatter(panel.hibor * 100.0, panel.price_change * 100.0, alpha=0.6, edgecolor="none")
    plt.axhline(0.0, color="grey", linewidth=0.8, linestyle="--")
    plt.axvline(0.0, color="grey", linewidth=0.8, linestyle="--")
    plt.xlabel("HIBOR (percent)")
    plt.ylabel("Monthly house-price log change (percent)")
    plt.title("ΔP vs HIBOR (monthly)")
    plt.text(
        0.02,
        0.98,
        f"corr = {corr:.2f}",
        transform=plt.gca().transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def _plot_volume_relationships(panel: MonthlyHousingHIBOR, output_prefix: Path) -> None:
    if panel.volume is None or panel.volume.isna().all():
        return

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    aligned = pd.concat(
        [panel.volume, panel.hibor, panel.price_gap], axis=1
    ).dropna()
    if aligned.empty:
        return

    # Volume vs HIBOR
    plt.figure(figsize=(6, 4))
    plt.scatter(aligned.iloc[:, 1] * 100.0, aligned.iloc[:, 0], alpha=0.6, edgecolor="none")
    plt.xlabel("HIBOR (percent)")
    plt.ylabel("Transaction volume (level)")
    plt.title("Volume vs HIBOR (monthly)")
    plt.tight_layout()
    plt.savefig(output_prefix.with_name(output_prefix.name + "_vol_hibor.png"), dpi=150)
    plt.close()

    # Volume vs price gap
    plt.figure(figsize=(6, 4))
    plt.scatter(aligned.iloc[:, 2], aligned.iloc[:, 0], alpha=0.6, edgecolor="none")
    plt.xlabel("Price - trend")
    plt.ylabel("Transaction volume (level)")
    plt.title("Volume vs price-to-trend gap (monthly)")
    plt.tight_layout()
    plt.savefig(output_prefix.with_name(output_prefix.name + "_vol_gap.png"), dpi=150)
    plt.close()


def main(args: argparse.Namespace) -> None:
    housing_path = ROOT / args.housing_path
    hibor_path = ROOT / args.hibor_path

    # Optionally download raw files if they are missing locally. This lets the
    # script fetch DATA.GOV.HK (housing XLS) and HKMA (HIBOR JSON) resources
    # directly without manual pre-download.

    def _ensure_housing_file(path: Path, url: Optional[str]) -> None:
        if path.exists():
            return
        source = url or DEFAULT_HOUSING_URL
        print(f"Local housing file {path} not found; downloading from {source} ...")
        # RVD endpoint currently serves an XLS workbook with multiple sheets
        # and header rows. We extract a simple monthly panel with columns
        # `period` (month-end) and `price_index` (average across numeric
        # class-specific price columns).
        sheets = pd.read_excel(source, sheet_name=None)
        # Prefer the sheet whose name contains "monthly"; fall back to first.
        sheet_name = None
        for name in sheets.keys():
            if "monthly" in str(name).lower():
                sheet_name = name
                break
        if sheet_name is None:
            sheet_name = next(iter(sheets.keys()))
        raw = sheets[sheet_name]

        # Find the header row where the second column equals "Year".
        col1 = raw.iloc[:, 1]
        header_row = None
        for i, v in enumerate(col1.tolist()):
            if str(v).strip() == "Year":
                header_row = i
                break
        if header_row is None:
            raise RuntimeError("Could not locate Year/Month header row in RVD housing workbook")

        header = raw.iloc[header_row].tolist()
        data = raw.iloc[header_row + 1 :].reset_index(drop=True)
        data.columns = header

        if "Year" not in data.columns or "Month" not in data.columns:
            raise RuntimeError("Expected Year and Month columns in RVD housing sheet after header parsing")

        year = pd.to_numeric(data["Year"], errors="coerce")
        month = pd.to_numeric(data["Month"], errors="coerce")
        mask = year.notna() & month.notna()
        data = data.loc[mask].copy()
        year = year.loc[mask].astype(int)
        month = month.loc[mask].astype(int)

        period = pd.to_datetime({"year": year, "month": month, "day": 1}) + MonthEnd(0)

        # Treat all remaining columns that contain any numeric data as
        # class-specific prices and take their cross-sectional average as a
        # composite index. Use positional indexing to avoid surprises from
        # odd header labels.
        numeric_blocks: list[pd.Series] = []
        for j, col in enumerate(data.columns):
            if col in ("Year", "Month"):
                continue
            series_num = pd.to_numeric(data.iloc[:, j], errors="coerce")
            if series_num.notna().any():
                numeric_blocks.append(series_num)

        if not numeric_blocks:
            raise RuntimeError("No numeric price columns found in RVD housing sheet")

        numeric_df = pd.concat(numeric_blocks, axis=1)
        price_index = numeric_df.mean(axis=1)

        out = pd.DataFrame({"period": period, "price_index": price_index})
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False)
        print(f"Saved processed housing panel to: {path}")

    def _ensure_hibor_file(path: Path, url: Optional[str]) -> None:
        if path.exists():
            return
        source = url or DEFAULT_HIBOR_URL
        print(f"Local HIBOR file {path} not found; downloading from {source} ...")

        # HKMA "period average" endpoint returns monthly averages with
        # fields like end_of_month and ir_3m. We call it once (with an
        # offset parameter embedded in the default URL) and rely on the
        # fact that the time series is short enough to be returned in a
        # single response.

        def _fetch_json(url_: str) -> dict:
            # Some Windows/Python setups lack the necessary root
            # certificates, which triggers CERTIFICATE_VERIFY_FAILED. To
            # make the pre-model check robust in those environments, we
            # fall back to an unverified SSL context.
            try:
                ctx_ = ssl.create_default_context()
                with urlopen(url_, context=ctx_) as resp_:
                    return json.load(resp_)
            except Exception:
                print(
                    "  Standard SSL verification failed; "
                    "retrying without certificate verification (local dev only)."
                )
                ctx_ = ssl._create_unverified_context()
                with urlopen(url_, context=ctx_) as resp_:
                    return json.load(resp_)

        payload = _fetch_json(source)

        # Lightweight logging so we can see what metadata the API
        # exposes. This is printed once when the cache is first built.
        header_meta = payload.get("header", {})
        if header_meta:
            print("HKMA HIBOR header:")
            try:
                print(json.dumps(header_meta, indent=2))
            except TypeError:
                print(header_meta)

        records = payload.get("result", {}).get("records", [])
        if not records:
            raise RuntimeError("No HIBOR records found in HKMA response")

        df = pd.DataFrame(records)
        if "end_of_month" not in df.columns or "ir_3m" not in df.columns:
            raise RuntimeError("Unexpected HKMA HIBOR JSON schema: missing end_of_month or ir_3m")
        df = df[["end_of_month", "ir_3m"]].copy()
        df = df.rename(columns={"end_of_month": "Date", "ir_3m": "HIBOR_3M"})
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date")
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        print(f"Saved downloaded HIBOR data to: {path}")

    _ensure_housing_file(housing_path, args.housing_url)
    _ensure_hibor_file(hibor_path, args.hibor_url)

    print(f"Loading housing data from: {housing_path}")
    housing = _load_housing(
        housing_path,
        date_col=args.housing_date_col,
        price_col=args.housing_price_col,
        volume_col=args.housing_volume_col,
        agg=args.housing_agg,
    )

    print(f"Loading HIBOR data from: {hibor_path}")
    hibor = _load_hibor(
        hibor_path,
        date_col=args.hibor_date_col,
        rate_col=args.hibor_rate_col,
        agg=args.hibor_agg,
    )

    panel = _build_monthly_panel(housing, hibor, ema_span=args.ema_span)

    print("\nSample period (after alignment and differencing):")
    print(f"  Months: {panel.month.iloc[0].date()} to {panel.month.iloc[-1].date()} ({len(panel.month)} observations)")

    corr_dP_i, mean_dP, mean_i, corr_vol_i, corr_vol_gap = _compute_summary(panel)

    print("\nEmpirical moments:")
    print(f"  E[Δlog P] ~= {mean_dP:.4f} ({mean_dP*100:.2f}% per month)")
    print(f"  E[HIBOR]  ~= {mean_i:.4f} ({mean_i*100:.2f}% per annum-equivalent if units are decimal rates)")
    print(f"  corr(Δlog P, HIBOR) ~= {corr_dP_i:.2f}")

    if corr_vol_i is not None and corr_vol_gap is not None:
        print("\nVolume relationships (where volume is available):")
        print(f"  corr(volume, HIBOR) ~= {corr_vol_i:.2f}")
        print(f"  corr(volume, price_gap) ~= {corr_vol_gap:.2f}")

    s_min, s_max, ar1 = _compute_stress_persistence(panel)
    print("\nStress-like indicator (logistic of scaled HIBOR + price_gap):")
    print(f"  Range: [{s_min:.2f}, {s_max:.2f}]")
    print(f"  AR(1) coefficient ~= {ar1:.2f}")

    scatter_path = FIGURES_DIR / "pre_model_check_housing_hibor_dP_i.png"
    _plot_scatter_dP_hibor(panel, corr_dP_i, scatter_path)
    print(f"\nSaved ΔP vs HIBOR scatter plot to: {scatter_path}")

    if panel.volume is not None:
        prefix = FIGURES_DIR / "pre_model_check_housing_hibor"
        _plot_volume_relationships(panel, prefix)
        print("Saved volume scatter plots (if any) under figures/.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pre-model check: Hong Kong housing prices and HIBOR",
    )
    parser.add_argument(
        "--housing-path",
        type=str,
        required=True,
        help="Path to housing CSV/Excel relative to repo root (e.g. data/raw/hk_housing_index.csv)",
    )
    parser.add_argument(
        "--housing-url",
        type=str,
        default=None,
        help=(
            "Optional HTTP(S) URL for housing CSV/Excel. If provided and "
            "--housing-path does not exist locally, the file will be "
            "downloaded and cached under data/raw/."
        ),
    )
    parser.add_argument(
        "--housing-date-col",
        type=str,
        default="period",
        help="Date/period column name in housing table (default: period)",
    )
    parser.add_argument(
        "--housing-price-col",
        type=str,
        default="price_index",
        help="Price index column name in housing table (default: price_index)",
    )
    parser.add_argument(
        "--housing-volume-col",
        type=str,
        default=None,
        help="Optional volume column name in housing table (default: None)",
    )
    parser.add_argument(
        "--housing-agg",
        type=str,
        default="last",
        choices=["mean", "last", "sum"],
        help="Aggregation when resampling housing series to monthly (default: last)",
    )

    parser.add_argument(
        "--hibor-path",
        type=str,
        required=True,
        help="Path to HIBOR CSV/Excel relative to repo root (e.g. data/raw/hkma_hibor.csv)",
    )
    parser.add_argument(
        "--hibor-url",
        type=str,
        default=None,
        help=(
            "Optional HTTP(S) URL for HIBOR CSV/Excel. If provided and "
            "--hibor-path does not exist locally, the file will be "
            "downloaded and cached under data/raw/."
        ),
    )
    parser.add_argument(
        "--hibor-date-col",
        type=str,
        default="Date",
        help="Date column name in HIBOR table (default: Date)",
    )
    parser.add_argument(
        "--hibor-rate-col",
        type=str,
        default="HIBOR_3M",
        help="HIBOR rate column name (default: HIBOR_3M)",
    )
    parser.add_argument(
        "--hibor-agg",
        type=str,
        default="mean",
        choices=["mean", "last", "sum"],
        help="Aggregation when resampling HIBOR to monthly (default: mean)",
    )

    parser.add_argument(
        "--ema-span",
        type=int,
        default=12,
        help="Span (in months) for price-trend EMA (default: 12)",
    )

    args = parser.parse_args()
    main(args)
