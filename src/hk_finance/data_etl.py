"""ETL helpers: load external tables and align to monthly buckets."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def load_series_table(path: Path, date_col: str = "period") -> pd.DataFrame:
    """Load CSV/Excel with a date or period column; return parsed DataFrame."""
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    if date_col not in df.columns:
        raise ValueError(f"Missing {date_col} in {path}")
    df[date_col] = pd.to_datetime(df[date_col])
    return df.sort_values(date_col)


def to_monthly(df: pd.DataFrame, date_col: str, value_cols: list[str], how: str = "mean") -> pd.DataFrame:
    """Resample to month-end. `how` is mean|last|sum for value aggregation."""
    d = df.set_index(date_col).sort_index()
    if how == "mean":
        g = d[value_cols].resample("ME").mean()
    elif how == "last":
        g = d[value_cols].resample("ME").last()
    elif how == "sum":
        g = d[value_cols].resample("ME").sum()
    else:
        raise ValueError("how must be mean|last|sum")
    out = g.reset_index().rename(columns={date_col: "month"})
    out["month"] = pd.to_datetime(out["month"])
    return out


def merge_on_month(*frames: pd.DataFrame, on: str = "month") -> pd.DataFrame:
    """Outer merge multiple monthly frames on `on`."""
    if not frames:
        return pd.DataFrame()
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on=on, how="outer")
    return out.sort_values(on)


def write_processed(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def build_housing_hibor_panel(
    housing_path: Path,
    hibor_path: Path,
    *,
    housing_date_col: str = "period",
    housing_price_col: str = "price_index",
    housing_volume_col: Optional[str] = None,
    hibor_date_col: str = "Date",
    hibor_rate_col: str = "HIBOR_3M",
    housing_agg: str = "last",
    hibor_agg: str = "mean",
    ema_span: int = 12,
) -> pd.DataFrame:
    """Build a monthly housing–HIBOR panel from raw tables.

    This is a reusable counterpart to the ad hoc logic in
    ``scripts/pre_model_check_housing_hibor.py``. It:

    - loads a housing price table (and optional volume),
    - loads a HIBOR table,
    - resamples both to month-end,
    - merges them on month,
    - constructs simple price trend / gap features.

    Parameters
    ----------
    housing_path, hibor_path:
        Paths to raw CSV/Excel tables.
    housing_date_col, housing_price_col, housing_volume_col:
        Column names in the housing table. ``housing_volume_col`` may be
        ``None`` if no volume information is available.
    hibor_date_col, hibor_rate_col:
        Column names in the HIBOR table.
    housing_agg, hibor_agg:
        Aggregation modes passed to :func:`to_monthly` ("mean" | "last" | "sum").
    ema_span:
        Span (in months) for the exponential moving average used as a simple
        price trend proxy.
    """

    housing_path = Path(housing_path)
    hibor_path = Path(hibor_path)

    # Housing leg
    housing = load_series_table(housing_path, date_col=housing_date_col)
    if housing_price_col not in housing.columns:
        raise ValueError(f"Missing housing price column {housing_price_col!r} in {housing_path}")

    value_cols = [housing_price_col]
    # Volume is optional: if the requested column is missing, proceed without
    # a volume series rather than failing the entire panel build.
    include_volume = False
    if housing_volume_col is not None:
        if housing_volume_col in housing.columns:
            value_cols.append(housing_volume_col)
            include_volume = True

    housing_m = to_monthly(housing, date_col=housing_date_col, value_cols=value_cols, how=housing_agg)
    housing_m = housing_m.rename(columns={housing_price_col: "price"})
    if include_volume and housing_volume_col is not None:
        housing_m = housing_m.rename(columns={housing_volume_col: "volume"})

    # HIBOR leg
    hibor = load_series_table(hibor_path, date_col=hibor_date_col)
    if hibor_rate_col not in hibor.columns:
        raise ValueError(f"Missing HIBOR rate column {hibor_rate_col!r} in {hibor_path}")

    hibor_m = to_monthly(hibor, date_col=hibor_date_col, value_cols=[hibor_rate_col], how=hibor_agg)
    hibor_m = hibor_m.rename(columns={hibor_rate_col: "hibor"})

    # HKMA-style HIBOR series are typically reported in percent; convert to
    # decimal so that they are directly comparable to the model's rate scale.
    hibor_m["hibor"] = hibor_m["hibor"] / 100.0

    merged = merge_on_month(housing_m, hibor_m)
    merged = merged.dropna(subset=["price", "hibor"]).copy()

    merged["log_price"] = np.log(merged["price"])
    merged["price_change"] = merged["log_price"].diff()

    # Simple exponential-moving-average trend and deviation from trend.
    merged["price_trend"] = merged["price"].ewm(span=ema_span, adjust=False).mean()
    merged["price_gap"] = merged["price"] - merged["price_trend"]

    # Drop initial NaNs from differencing / EMA while preserving month index.
    merged = merged.dropna(subset=["price_change", "price_trend"])

    return merged
