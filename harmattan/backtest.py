"""Vintage-aware backtesting: only let the model see what existed on the day.

Two ways to fool yourself in epidemic forecasting, both easy:

1. Train on a season, then report your score on that same season. The fix is a
   frozen holdout, and in this project 2025-26 is it. Nothing is tuned on it.
2. Feed the model the final, revised surveillance numbers while pretending it
   is forecasting live. NHSN backfills for weeks, so the value you see in
   January for last week is not the value that ends up in the record. The fix
   is `hub.snapshot`, which rebuilds the data exactly as of a given Wednesday.

Both are enforced here rather than left to discipline.
"""

import inspect
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import hub
from .scoring import (FLUSIGHT_QUANTILES, absolute_error, interval_coverage,
                      wis, wis_components)

# The reference dates for each hub season, taken from the submission files.
SEASONS = {
    "2023-24": ("2023-10-07", "2024-05-11"),
    "2024-25": ("2024-11-16", "2025-05-31"),
    "2025-26": ("2025-11-22", "2026-05-30"),
}
HOLDOUT = "2025-26"


def season_reference_dates(season):
    lo, hi = SEASONS[season]
    return pd.date_range(lo, hi, freq="W-SAT")


def _takes_as_of(model):
    try:
        return "as_of" in inspect.signature(model.fit).parameters
    except (TypeError, ValueError):
        return False


@dataclass
class Task:
    """One thing to forecast: a location, a horizon, and the week it lands on."""
    reference_date: pd.Timestamp
    location: str
    horizon: int
    target_end_date: pd.Timestamp


def tasks_for(reference_date, locations, horizons=(0, 1, 2, 3)):
    ref = pd.Timestamp(reference_date)
    return [Task(ref, loc, h, ref + pd.Timedelta(weeks=h))
            for loc in locations for h in horizons]


def run(model, season, ts=None, truth=None, horizons=(0, 1, 2, 3),
        locations=None, progress=True, keep_quantiles=False):
    """Walk a season week by week, forecasting with only the day's data.

    `model` is any object with
        fit(history)                  -> called once per reference date
        predict(location, horizon)    -> array of 23 quantiles
    where `history` is the as-of snapshot: columns location, target_end_date,
    observation.

    Returns a DataFrame of scored forecasts with the same columns the hub
    evaluation uses, so it drops straight into the leaderboard comparison.
    """
    ts = hub.load_time_series() if ts is None else ts
    truth = hub.load_oracle() if truth is None else truth
    if locations is None:
        locations = sorted(x for x in truth["location"].unique() if x != "US")

    out = []
    for ref in season_reference_dates(season):
        # A Wednesday-night deadline sees data published up to that Wednesday.
        as_of = ref - pd.Timedelta(days=3)
        history = hub.snapshot(ts, as_of)
        if history.empty:
            continue
        model.fit(history, as_of=as_of) if _takes_as_of(model) else model.fit(history)
        preds, keys = [], []
        for t in tasks_for(ref, locations, horizons):
            q = model.predict(t.location, t.horizon)
            if q is None:
                continue
            preds.append(q)
            keys.append(t)
        if not preds:
            continue
        frame = pd.DataFrame({
            "reference_date": [k.reference_date for k in keys],
            "location": [k.location for k in keys],
            "horizon": [k.horizon for k in keys],
            "target_end_date": [k.target_end_date for k in keys],
        })
        frame = frame.reset_index(drop=True)
        q = np.sort(np.asarray(preds, dtype=np.float64), axis=1)
        frame = frame.join(pd.DataFrame(q, columns=[str(x) for x in FLUSIGHT_QUANTILES]))
        merged = frame.merge(truth, on=["target_end_date", "location"], how="inner")
        if merged.empty:
            continue
        qm = merged[[str(x) for x in FLUSIGHT_QUANTILES]].to_numpy(dtype=np.float64)
        y = merged["observed"].to_numpy(dtype=np.float64)
        sharp, over, under = wis_components(y, qm)
        frame_out = pd.DataFrame({
            "reference_date": merged["reference_date"],
            "location": merged["location"],
            "horizon": merged["horizon"],
            "observed": y,
            "median": qm[:, len(FLUSIGHT_QUANTILES) // 2],
            "wis": wis(y, qm),
            "ae": absolute_error(y, qm),
            "cov50": interval_coverage(y, qm, 0.50),
            "cov95": interval_coverage(y, qm, 0.95),
            "sharpness": sharp,
            "over": over,      # forecast too high
            "under": under,    # forecast too low
        })
        if keep_quantiles:
            qcols = [str(x) for x in FLUSIGHT_QUANTILES]
            frame_out = pd.concat(
                [frame_out.reset_index(drop=True),
                 merged[qcols].reset_index(drop=True)], axis=1)
        out.append(frame_out)
        if progress:
            print(f"  {ref.date()}  {len(merged):5d} scored  "
                  f"meanWIS {out[-1]['wis'].mean():8.3f}", flush=True)
        del frame_out
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def summarize(scored):
    return {
        "n": int(len(scored)),
        "wis": float(scored["wis"].mean()),
        "mae": float(scored["ae"].mean()),
        "cov50": float(scored["cov50"].mean() * 100),
        "cov95": float(scored["cov95"].mean() * 100),
    }
