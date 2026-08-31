"""Select hyperparameters across both training seasons, not one.

Why this file exists, in full, because it is the most useful thing in the repo.

The first selection pass calibrated on 2023-24, scored every configuration on
2024-25, and took the winner. That winner scored 97.04 on 2024-25, against
145.55 for the CDC baseline and 100.41 for the CDC's own ensemble. It looked
like a model that would have placed near the top of that season.

On the sealed 2025-26 holdout the same configuration scored 97.76 against the
baseline's 97.89: a relative WIS of 0.999, rank 41 of 59. Identical to
forecasting "next week looks like this week".

Nothing was wrong with the code. The protocol was wrong. Four hyperparameters
chosen against a single season is a sample of one, and flu seasons differ from
each other more than configurations do. 2024-25 was severe and fairly
synchronised across states, which is why leaning entirely on the national trend
(pool = 1.0) won there and did nothing in 2025-26.

So: leave-one-season-out. Calibrate on one training season, score on the other,
swap, and keep the configuration that holds up on both rather than the one that
wins on either. The holdout is still not consulted.

One honest caveat: the fold that scores 2023-24 calibrates its residuals on
2024-25, which is later in time. For choosing structural hyperparameters, that
is ordinary cross-validation and does not leak the holdout, but it is not a
simulation of live forecasting and no number from it is reported as one.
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

FOLDS = [("2023-24", "2024-25"), ("2024-25", "2023-24")]

GRID = {
    "window": [4, 6, 8, 10],
    "damping": [0.6, 0.75, 0.85],
    "pool": [0.0, 0.35, 0.65, 1.0],
    "spread": [1.15, 1.3, 1.5],
}


def main():
    t0 = time.time()
    ts = hub.load_time_series()
    truth = hub.load_oracle()
    locations = sorted(x for x in truth["location"].unique() if x != "US")

    keys = list(GRID)
    combos = list(itertools.product(*(GRID[k] for k in keys)))
    print(f"{len(combos)} configurations x {len(FOLDS)} folds", flush=True)

    # Each fold's baseline, so a configuration is judged by skill relative to
    # the reference model rather than by raw WIS. Seasons differ in severity by
    # a factor of three; averaging raw WIS across them would just let the
    # harder season decide everything.
    base = {"2023-24": 47.28, "2024-25": 145.55}

    rows, cache = [], {}
    for i, combo in enumerate(combos, 1):
        cfg = dict(zip(keys, combo))
        rec = {**cfg}
        rels = []
        for cal, sel in FOLDS:
            shape = (cfg["window"], cfg["damping"], cfg["pool"], cal)
            if shape not in cache:
                m = Harmattan(**{**cfg, "spread": 1.0})
                m.calibrate(ts, [cal], locations, verbose=False)
                cache[shape] = (m.residuals, m._fallback)
            model = Harmattan(**cfg)
            model.residuals, model._fallback = cache[shape]
            scored = backtest.run(model, sel, ts=ts, truth=truth,
                                  locations=locations, progress=False)
            s = backtest.summarize(scored)
            rec[f"wis_{sel}"] = s["wis"]
            rec[f"cov95_{sel}"] = s["cov95"]
            rels.append(s["wis"] / base[sel])
        rec["rel_mean"] = float(np.mean(rels))
        rec["rel_worst"] = float(np.max(rels))
        rows.append(rec)
        if i % 20 == 0 or i == len(combos):
            print(f"  [{i:3d}/{len(combos)}] best mean skill "
                  f"{min(r['rel_mean'] for r in rows):.4f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "benchmarks" / "tuning_cv.csv", index=False)

    # Chosen on worst-season skill, not mean: the point of this exercise is a
    # configuration that does not fall apart on a season it has not seen, and
    # the mean would happily hide one bad fold behind one good one.
    df = df.sort_values("rel_worst").reset_index(drop=True)
    print("\ntop 12 by worst-fold relative skill (lower is better)")
    cols = keys + ["wis_2023-24", "wis_2024-25", "rel_mean", "rel_worst"]
    print(df[cols].head(12).to_string(index=False, float_format="%.4f"))

    best = df.iloc[0]
    cfg = {k: best[k] for k in keys}
    print(f"\nchosen: {cfg}")
    print(f"  worst-fold skill {best['rel_worst']:.4f}, "
          f"mean {best['rel_mean']:.4f}")

    prev = json.loads((ROOT / "benchmarks" / "chosen_config.json").read_text())
    print(f"  single-season pick was: {prev}")
    row = df[(df["window"] == prev["window"]) & (df["damping"] == prev["damping"])
             & (df["pool"] == prev["pool"]) & (df["spread"] == prev["spread"])]
    if len(row):
        r = row.iloc[0]
        print(f"  that pick's worst-fold skill: {r['rel_worst']:.4f} "
              f"(2023-24 WIS {r['wis_2023-24']:.2f}, "
              f"2024-25 WIS {r['wis_2024-25']:.2f})")

    (ROOT / "benchmarks" / "chosen_config_cv.json").write_text(
        json.dumps({k: float(v) for k, v in cfg.items()}, indent=1))
    print(f"\n{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
