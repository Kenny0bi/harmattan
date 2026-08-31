"""Produce this week's FluSight submission and check it would be accepted.

Runs from a light data fetch rather than the 2 GB hub clone: the only thing
needed to forecast is the target time series, which is one file. That is what
lets this run unattended in CI every Wednesday.

  python scripts/forecast_week.py                  # this week
  python scripts/forecast_week.py 2026-11-21       # a specific reference date

Writes submissions/<team>-<model>/<reference_date>-<team>-<model>.csv, which is
the path and filename the hub expects inside its own model-output directory.
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harmattan import hub
from harmattan.models import Harmattan
from harmattan.submit import build, next_reference_date, validate, write

TS_URL = ("https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub/"
          "main/target-data/time-series.csv")
TRAIN = ["2023-24", "2024-25"]


def fetch_target_data(dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"using cached {dest}")
        return dest
    print(f"downloading {TS_URL}", flush=True)
    urllib.request.urlretrieve(TS_URL, dest)
    print(f"  {dest.stat().st_size / 1e6:.1f} MB", flush=True)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference_date", nargs="?", default=None)
    ap.add_argument("--out", default=str(ROOT / "submissions"))
    args = ap.parse_args()

    ref = pd.Timestamp(args.reference_date) if args.reference_date \
        else next_reference_date()
    if ref.dayofweek != 5:
        raise SystemExit(f"{ref.date()} is not a Saturday")
    print(f"reference date {ref.date()}", flush=True)

    csv = fetch_target_data(ROOT / "data" / "hub" / "target-data" / "time-series.csv")
    ts = hub.load_time_series()

    # The deadline is 11pm Eastern on the Wednesday before the reference date,
    # so the model sees data published up to that Wednesday and no later.
    as_of = ref - pd.Timedelta(days=3)
    history = hub.snapshot(ts, as_of)
    if history.empty:
        raise SystemExit(f"no data available as of {as_of.date()}")
    latest = history["target_end_date"].max()
    print(f"latest observed week: {latest.date()} "
          f"({(as_of - latest).days} days before the deadline)", flush=True)

    cfg = json.loads((ROOT / "benchmarks" / "chosen_config_cv.json").read_text())
    cfg = {k: (int(v) if k in ("window", "neighbours")
               else v if isinstance(v, str) else float(v))
           for k, v in cfg.items()}
    print(f"configuration: {cfg}", flush=True)

    locations = sorted(ts["location"].unique())
    model = Harmattan(**cfg)
    model.calibrate(ts, TRAIN, [x for x in locations if x != "US"], verbose=True)
    model.fit(history, as_of=as_of)

    df = build(model, ref, locations)
    validate(df, locations)
    path = write(df, args.out)
    print(f"\nwrote {path}")
    print(f"  {len(df):,} rows, {df['location'].nunique()} locations, "
          f"horizons {sorted(df['horizon'].unique())}")
    med = df[(df["output_type_id"] == 0.5) & (df["location"] == "US")]
    print("\n  US national median forecast:")
    for _, r in med.sort_values("horizon").iterrows():
        print(f"    {r['target_end_date']}  {r['value']:,.0f}")


if __name__ == "__main__":
    main()
