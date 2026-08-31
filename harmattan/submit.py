"""Turn a week's forecasts into a file the FluSight hub will accept.

The hub validates submissions automatically on the pull request, and a
malformed file is rejected without ceremony, so the checks that matter are the
ones that run before anything is pushed:

  - exactly the 23 required quantile levels for every task
  - horizons 0 to 3 for all 53 locations, including the US aggregate
  - non-negative values, monotone across quantile levels
  - target_end_date consistent with reference_date and horizon
  - the reference date is the Saturday following a Wednesday deadline

`validate` raises on anything wrong. Nothing gets written that would not pass.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .hub import QUANTILE_COLS
from .scoring import FLUSIGHT_QUANTILES

TARGET = "wk inc flu hosp"
HORIZONS = (0, 1, 2, 3)


def next_reference_date(today=None):
    """The reference date a forecast made today would be submitted for.

    Deadline is 11pm Eastern on Wednesday; the reference date is the Saturday
    of that same week.
    """
    today = pd.Timestamp(today or pd.Timestamp.today().normalize())
    # Monday=0 ... Saturday=5
    days_ahead = (5 - today.dayofweek) % 7
    return today + pd.Timedelta(days=days_ahead)


def build(model, reference_date, locations, horizons=HORIZONS):
    """Long-format rows in the hub's schema."""
    ref = pd.Timestamp(reference_date)
    rows = []
    for loc in locations:
        for h in horizons:
            q = model.predict(loc, h)
            if q is None:
                continue
            for level, value in zip(FLUSIGHT_QUANTILES, np.asarray(q, float)):
                rows.append((ref.date().isoformat(), h, TARGET,
                             (ref + pd.Timedelta(weeks=h)).date().isoformat(),
                             loc, "quantile", level, float(value)))
    return pd.DataFrame(rows, columns=[
        "reference_date", "horizon", "target", "target_end_date", "location",
        "output_type", "output_type_id", "value"])


def validate(df, locations, horizons=HORIZONS, strict_locations=True):
    """Raise unless this file would pass the hub's checks. Returns the frame."""
    need = {round(q, 6) for q in QUANTILE_COLS}
    if df.empty:
        raise ValueError("empty submission")

    for col in ("reference_date", "horizon", "target", "target_end_date",
                "location", "output_type", "output_type_id", "value"):
        if col not in df.columns:
            raise ValueError(f"missing column {col}")

    if set(df["target"]) != {TARGET}:
        raise ValueError(f"unexpected targets: {set(df['target'])}")
    if set(df["output_type"]) != {"quantile"}:
        raise ValueError("only quantile output is written here")

    refs = set(df["reference_date"])
    if len(refs) != 1:
        raise ValueError(f"one reference date per file, got {refs}")
    ref = pd.Timestamp(next(iter(refs)))
    if ref.dayofweek != 5:
        raise ValueError(f"reference date {ref.date()} is not a Saturday")

    if not np.isfinite(df["value"]).all():
        raise ValueError("non-finite values")
    if (df["value"] < 0).any():
        raise ValueError("negative admissions")

    if strict_locations:
        missing = set(locations) - set(df["location"])
        if missing:
            raise ValueError(f"missing locations: {sorted(missing)}")

    for (loc, h), g in df.groupby(["location", "horizon"]):
        if h not in horizons:
            raise ValueError(f"unexpected horizon {h}")
        got = {round(float(x), 6) for x in g["output_type_id"]}
        if got != need:
            raise ValueError(f"{loc} h{h}: quantile levels do not match "
                             f"({len(got)} given, {len(need)} required)")
        ordered = g.sort_values("output_type_id")["value"].to_numpy(float)
        if (np.diff(ordered) < -1e-9).any():
            raise ValueError(f"{loc} h{h}: quantiles cross")
        expect = (ref + pd.Timedelta(weeks=int(h))).date().isoformat()
        if set(g["target_end_date"]) != {expect}:
            raise ValueError(f"{loc} h{h}: target_end_date should be {expect}")

    n_expected = len(locations) * len(horizons) * len(need)
    if strict_locations and len(df) != n_expected:
        raise ValueError(f"expected {n_expected} rows, got {len(df)}")
    return df


def write(df, out_dir, team="harmattan", model="harmattan"):
    """Write `<reference_date>-<team>-<model>.csv` where the hub expects it."""
    ref = str(df["reference_date"].iloc[0])
    out_dir = Path(out_dir) / f"{team}-{model}"
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{ref}-{team}-{model}.csv"
    df.to_csv(p, index=False)
    return p
