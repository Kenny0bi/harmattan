"""Hyperparameter search on the training seasons only.

The protocol, which matters more than the search:

  calibrate on   2023-24        (residual pools)
  select on      2024-25        (the score every configuration is judged by)
  never touch    2025-26        (the holdout, scored once, at the end)

Reporting a rank on a season you tuned on is the oldest way to produce an
flattering number that means nothing. The holdout is the whole point of the
project, so it stays sealed until the configuration is frozen.
"""

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harmattan import backtest, hub
from harmattan.models import Harmattan

CALIBRATE_ON = ["2023-24"]
SELECT_ON = "2024-25"

# First pass was window [3,4,6,8], damping [0,.4,.6,.75,.9], pool [0,.2,.35,.5],
# spread [1,1.15,1.3,1.5]: 320 configurations, best 98.22 at window 8, pool 0.5.
# Both of those sat on the edge of the grid, which usually means the optimum is
# outside it, so the search was extended rather than accepted. Coarse results
# are kept in tuning_coarse.csv.
GRID = {
    "window": [8, 10, 12, 14],
    "damping": [0.6, 0.75, 0.85],
    "pool": [0.5, 0.65, 0.8, 1.0],
    "spread": [1.15, 1.3, 1.45],
}


def main():
    t0 = time.time()
    ts = hub.load_time_series()
    truth = hub.load_oracle()
    locations = sorted(x for x in truth["location"].unique() if x != "US")

    keys = list(GRID)
    combos = list(itertools.product(*(GRID[k] for k in keys)))
    print(f"{len(combos)} configurations, calibrating on {CALIBRATE_ON}, "
          f"selecting on {SELECT_ON}", flush=True)

    rows = []
    # The residual pools depend on window/damping/pool but not on spread, so
    # calibration is cached across the spread axis. That is a 4x saving and the
    # only reason this search finishes on a laptop.
    cache = {}
    for i, combo in enumerate(combos, 1):
        cfg = dict(zip(keys, combo))
        shape = (cfg["window"], cfg["damping"], cfg["pool"])
        if shape not in cache:
            m = Harmattan(**{**cfg, "spread": 1.0})
            m.calibrate(ts, CALIBRATE_ON, locations, verbose=False)
            cache[shape] = (m.residuals, m._fallback)
        model = Harmattan(**cfg)
        model.residuals, model._fallback = cache[shape]
        scored = backtest.run(model, SELECT_ON, ts=ts, truth=truth,
                              locations=locations, progress=False)
        s = backtest.summarize(scored)
        rows.append({**cfg, **s})
        if i % 20 == 0 or i == len(combos):
            print(f"  [{i:3d}/{len(combos)}] best so far "
                  f"{min(r['wis'] for r in rows):.3f}  ({time.time()-t0:.0f}s)",
                  flush=True)

    df = pd.DataFrame(rows).sort_values("wis").reset_index(drop=True)
    df.to_csv(ROOT / "benchmarks" / "tuning.csv", index=False)

    print(f"\ntop 12 configurations on {SELECT_ON}")
    print(df.head(12).to_string(index=False,
          formatters={"wis": "{:.2f}".format, "mae": "{:.2f}".format,
                      "cov50": "{:.1f}".format, "cov95": "{:.1f}".format}))

    best = df.iloc[0].to_dict()
    print("\nchosen:", {k: best[k] for k in keys})
    (ROOT / "benchmarks" / "chosen_config.json").write_text(
        json.dumps({k: best[k] for k in keys}, indent=1))
    print(f"\n{time.time()-t0:.0f}s total")


if __name__ == "__main__":
    main()
