"""Score every 2025-26 FluSight submission with my own WIS implementation.

Each forecast is scored twice, against two vintages of the truth:

  wis_final   the hub's oracle-output.csv, the fully revised NHSN data
  wis_may27   the data as it stood on 2026-05-27, the day the CDC Flu
              Modeling Unit published its season evaluation

Scoring against the May-27 vintage is what makes the reproduction check
possible: to match somebody's published number you have to score against the
numbers they had. Keeping both columns also measures how much NHSN's
backfill moves the leaderboard after the fact, which turns out to be small
but not zero.

Writes benchmarks/season_scores.parquet.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harmattan import hub
from harmattan.scoring import (absolute_error, interval_coverage, wis,
                               wis_components)

REPORT_DATE = "2026-05-27"


def main():
    t0 = time.time()
    final = hub.load_oracle().rename(columns={"observed": "obs_final"})
    ts = hub.load_time_series()
    vintage = hub.snapshot(ts, REPORT_DATE).rename(columns={"observation": "obs_may27"})
    truth = final.merge(vintage, on=["target_end_date", "location"], how="left")
    revised = (truth["obs_may27"].notna()
               & (truth["obs_may27"] != truth["obs_final"])).mean()
    print(f"truth rows: {len(truth)}, revised after {REPORT_DATE}: {100*revised:.1f}%",
          flush=True)

    models = hub.list_models()
    print(f"teams with 2025-26 submissions: {len(models)}", flush=True)

    frames, skipped = [], []
    for i, (team, files) in enumerate(sorted(models.items()), 1):
        rows = [hub.read_submission(ROOT / "data" / "hub" / "model-output" / team / f)
                for f in files]
        rows = [r for r in rows if r is not None]
        if not rows:
            skipped.append(team)
            continue
        sub = pd.concat(rows, ignore_index=True)
        merged = sub.merge(truth, on=["target_end_date", "location"], how="inner")
        if merged.empty:
            skipped.append(team)
            continue
        q = hub.quantile_matrix(merged)
        y_final = merged["obs_final"].to_numpy(dtype=np.float64)
        y_may = merged["obs_may27"].to_numpy(dtype=np.float64)
        have_may = np.isfinite(y_may)
        nan = lambda: np.full(len(merged), np.nan)
        wis_may, ae_may, c50_may, c95_may = nan(), nan(), nan(), nan()
        wis_may[have_may] = wis(y_may[have_may], q[have_may])
        ae_may[have_may] = absolute_error(y_may[have_may], q[have_may])
        c50_may[have_may] = interval_coverage(y_may[have_may], q[have_may], 0.50)
        c95_may[have_may] = interval_coverage(y_may[have_may], q[have_may], 0.95)
        out = pd.DataFrame({
            "model": team,
            "reference_date": merged["reference_date"],
            "horizon": merged["horizon"],
            "location": merged["location"],
            "observed": y_final,
            "observed_may27": y_may,
            "wis_final": wis(y_final, q),
            "wis_may27": wis_may,
            "ae": absolute_error(y_final, q),
            "ae_may27": ae_may,
            "cov50": interval_coverage(y_final, q, 0.50),
            "cov95": interval_coverage(y_final, q, 0.95),
            "cov50_may27": c50_may,
            "cov95_may27": c95_may,
        })
        # why the score is what it is: width paid for, plus the penalty for
        # each side the truth fell outside of
        sharp, over, under = wis_components(y_final, q)
        out["sharpness"], out["over"], out["under"] = sharp, over, under
        frames.append(out)
        print(f"[{i:2d}/{len(models)}] {team:<32} {len(out):6d} scored  "
              f"meanWIS {out['wis_final'].mean():8.3f}", flush=True)

    scores = pd.concat(frames, ignore_index=True)
    scores.to_parquet(ROOT / "benchmarks" / "season_scores.parquet", index=False)
    print(f"\nwrote {len(scores):,} scored forecasts from "
          f"{scores['model'].nunique()} models in {time.time()-t0:.1f}s")
    if skipped:
        print("skipped (no quantile rows for the main target):", ", ".join(skipped))


if __name__ == "__main__":
    main()
