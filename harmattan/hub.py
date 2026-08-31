"""Reading the FluSight hub: submissions, ground truth, and revision history.

The hub is a git repository of CSV and parquet files, one per team per week.
Nothing here is clever; it is just careful, because every downstream number
depends on lining these up correctly.
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

HUB = Path(__file__).resolve().parents[1] / "data" / "hub"
MAIN_TARGET = "wk inc flu hosp"

# 2025-26 reference dates, the completed season used for the backtest.
SEASON_2025 = re.compile(r"^(2025-1[12]|2026-0[1-5])-\d\d-")

QUANTILE_COLS = [
    0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99,
]


def load_oracle(target=MAIN_TARGET):
    """Observed values, one row per (target_end_date, location).

    The hub ships this with `horizon` duplicated across rows, so it collapses.
    """
    df = pd.read_csv(HUB / "target-data" / "oracle-output.csv",
                     dtype={"location": str})
    df = df[(df["target"] == target) & (df["output_type"] == "quantile")]
    df = df[["target_end_date", "location", "oracle_value"]].drop_duplicates()
    df = df.rename(columns={"oracle_value": "observed"})
    df["target_end_date"] = pd.to_datetime(df["target_end_date"])
    # 36 week-jurisdiction cells have no observation at all: a state that did
    # not report that week. There is nothing to score a forecast against, so
    # they are dropped rather than carried as NaN. Leaving them in is how they
    # end up inside a residual pool, where a single NaN turns every quantile of
    # that pool into NaN and quietly guts the predictive distribution.
    df = df[df["observed"].notna()]
    return df.reset_index(drop=True)


def load_time_series(target=MAIN_TARGET):
    """The versioned truth: what each week's value looked like as of each date.

    NHSN revises. A backtest that scores against the final numbers while
    letting the model see final numbers at forecast time is cheating twice
    over, so the model only ever gets the snapshot that existed on the day.
    """
    df = pd.read_csv(HUB / "target-data" / "time-series.csv",
                     dtype={"location": str})
    df = df[df["target"] == target]
    df = df[["as_of", "target_end_date", "location", "observation"]]
    df["as_of"] = pd.to_datetime(df["as_of"])
    df["target_end_date"] = pd.to_datetime(df["target_end_date"])
    df = df[df["observation"].notna()]
    return df.reset_index(drop=True)


def snapshot(ts, as_of):
    """The data a forecaster could actually see on `as_of`.

    Each `as_of` in the hub's time series carries the complete history as it
    stood that day, not just that week's new row, so the snapshot is simply the
    most recent vintage at or before the date. (Checked: the 2023-09-23 vintage
    holds 85 weeks going back to 2022-02-12, the 2026-07-08 vintage holds 231.)
    Rebuilding it row by row would give the same answer for roughly a hundred
    times the work, and this runs inside every backtest loop.
    """
    as_of = pd.Timestamp(as_of)
    available = ts["as_of"].unique()
    prior = available[available <= as_of]
    if len(prior) == 0:
        return ts.iloc[:0][["location", "target_end_date", "observation"]]
    v = ts[ts["as_of"] == prior.max()]
    # Two of the 96 vintages carry duplicate rows for the same week and
    # jurisdiction. The 2026-05-27 file is duplicated wholesale (11,889 exact
    # copies), which is harmless to averages but doubles every row count. The
    # 2026-02-04 file has 256 genuinely conflicting pairs, e.g. Alabama's week
    # ending 2026-01-24 appears as both 8 and 248. Left alone these put
    # repeated weeks into the per-location series and wreck the trend estimate.
    # Keeping the last occurrence is the right rule and it is measured, not
    # assumed: against the final revised values, last gives a median absolute
    # error of 1.0 with 120 exact matches, first gives 9.5 with none.
    v = v.drop_duplicates(["location", "target_end_date"], keep="last")
    return v[["location", "target_end_date", "observation"]]


def list_models(season=SEASON_2025):
    """Teams that submitted at least once in the season, with their file counts."""
    root = HUB / "model-output"
    out = {}
    for team in sorted(os.listdir(root)):
        d = root / team
        if not d.is_dir():
            continue
        files = [f for f in os.listdir(d) if season.match(f)]
        if files:
            out[team] = sorted(files)
    return out


def read_submission(path, target=MAIN_TARGET):
    """One team-week file, reduced to a wide quantile matrix.

    Returns columns: reference_date, horizon, target_end_date, location,
    and one column per quantile level.
    """
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, dtype={"location": str, "output_type_id": str})
    df.columns = [c.strip() for c in df.columns]
    df = df[(df["target"] == target) & (df["output_type"] == "quantile")].copy()
    if df.empty:
        return None
    df["location"] = df["location"].astype(str).str.zfill(2).replace({"US": "US"})
    # some teams write "US" which zfill leaves alone; guard the numeric ones only
    df.loc[df["location"].str.len() > 2, "location"] = df.loc[
        df["location"].str.len() > 2, "location"].str.replace("^0+", "", regex=True)
    df["output_type_id"] = df["output_type_id"].astype(float).round(6)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    wide = df.pivot_table(
        index=["reference_date", "horizon", "target_end_date", "location"],
        columns="output_type_id", values="value", aggfunc="first")
    have = [round(q, 6) for q in QUANTILE_COLS]
    missing = [q for q in have if q not in wide.columns]
    if missing:
        return None
    wide = wide[have]
    wide = wide.dropna()
    if wide.empty:
        return None
    wide = wide.reset_index()
    wide["reference_date"] = pd.to_datetime(wide["reference_date"])
    wide["target_end_date"] = pd.to_datetime(wide["target_end_date"])
    wide["horizon"] = wide["horizon"].astype(int)
    return wide


def quantile_matrix(wide):
    """The (n, 23) array of predicted quantiles, sorted so they are monotone.

    A handful of submissions have crossing quantiles from independent fits.
    Sorting each row is the standard, harmless repair, and it can only improve
    a proper score.
    """
    have = [round(q, 6) for q in QUANTILE_COLS]
    m = wide[have].to_numpy(dtype=np.float64)
    return np.sort(m, axis=1)
