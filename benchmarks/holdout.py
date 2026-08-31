"""The holdout. Run once, on a season the model has never seen.

Everything up to here was fitted or chosen on 2023-24 and 2024-25. This script
freezes that configuration, calibrates on both training seasons, forecasts the
2025-26 season week by week using only the data vintage available on each
Wednesday, and drops the result into the field of models that actually competed.

All models, mine included, are scored against the same final ground truth, over
the same task set: horizons 0 to 3, the 52 jurisdictions, reference dates
2025-11-22 to 2026-05-23. A rank means nothing unless everyone is measured on
the same thing.

Writes benchmarks/holdout_scores.parquet and benchmarks/holdout_rank.json.
"""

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
from harmattan.scoring import (absolute_error, interval_coverage, wis,
                               wis_components)

MODEL_NAME = "harmattan"
BASELINE = "FluSight-baseline"
LAST_REF = "2026-05-23"
TRAIN = ["2023-24", "2024-25"]


def pairwise_log_scale(by_model, reference):
    models = sorted(by_model)
    logs = {m: {k: np.log(v + 1.0) for k, v in d.items()} for m, d in by_model.items()}
    theta = {}
    for a in models:
        sa = logs[a]
        diffs = []
        for b in models:
            if a == b:
                continue
            sb = logs[b]
            common = list(sa.keys() & sb.keys())
            if not common:
                continue
            diffs.append(np.mean([sa[k] for k in common])
                         - np.mean([sb[k] for k in common]))
        theta[a] = float(np.mean(diffs)) if diffs else np.nan
    ref = theta[reference]
    return {m: float(np.exp(v - ref)) for m, v in theta.items()}


def main():
    t0 = time.time()
    which = sys.argv[1] if len(sys.argv) > 1 else "chosen_config_cv.json"
    cfg = json.loads((ROOT / "benchmarks" / which).read_text())
    cfg = {k: (int(v) if k in ("window", "neighbours")
               else v if isinstance(v, str) else float(v))
           for k, v in cfg.items()}
    print("frozen configuration:", cfg, flush=True)

    ts = hub.load_time_series()
    truth = hub.load_oracle()
    locations = sorted(x for x in truth["location"].unique() if x != "US")

    model = Harmattan(**cfg)
    print(f"calibrating on {TRAIN} (the holdout is not touched)", flush=True)
    model.calibrate(ts, TRAIN, locations, verbose=True)

    print("forecasting 2025-26 week by week", flush=True)
    scored = backtest.run(model, "2025-26", ts=ts, truth=truth,
                          locations=locations, progress=True,
                          keep_quantiles=True)
    scored = scored[scored["reference_date"] <= LAST_REF].copy()
    scored["model"] = MODEL_NAME
    scored.to_parquet(ROOT / "benchmarks" / "holdout_scores.parquet", index=False)
    mine = backtest.summarize(scored)
    print(f"\nharmattan on the holdout: {mine}", flush=True)

    # --- drop into the field, scored identically
    field = pd.read_parquet(ROOT / "benchmarks" / "season_scores.parquet")
    field = field[(field["horizon"].between(0, 3))
                  & (field["location"] != "US")
                  & (field["reference_date"] <= LAST_REF)]
    field = field[["model", "reference_date", "horizon", "location",
                   "wis_final", "ae", "cov50", "cov95", "sharpness",
                   "under", "over"]].rename(columns={"wis_final": "wis"})
    both = pd.concat([field, scored[["model", "reference_date", "horizon",
                                     "location", "wis", "ae", "cov50", "cov95",
                                     "sharpness", "under", "over"]]],
                     ignore_index=True)
    both["task"] = (both["reference_date"].astype("int64").astype(str) + "|"
                    + both["horizon"].astype(str) + "|" + both["location"])

    table = both.groupby("model").agg(
        wis=("wis", "mean"), mae=("ae", "mean"),
        cov50=("cov50", "mean"), cov95=("cov95", "mean"),
        sharpness=("sharpness", "mean"), under=("under", "mean"),
        over=("over", "mean"), n=("wis", "size")).reset_index()
    table["cov50"] *= 100
    table["cov95"] *= 100

    by_model = {m: dict(zip(g["task"], g["wis"])) for m, g in both.groupby("model")}
    table["rel_pairwise"] = table["model"].map(
        pairwise_log_scale(by_model, BASELINE))
    base = by_model[BASELINE]
    table["rel_simple"] = table["model"].map(
        {m: float(np.mean([s[k] for k in (s.keys() & base.keys())])
                  / np.mean([base[k] for k in (s.keys() & base.keys())]))
         for m, s in by_model.items()})

    # Completeness matters: a model that forecast two easy weeks is not
    # competing with one that forecast every week of the season.
    full = 4 * len(locations) * both["reference_date"].nunique()
    table["pct_complete"] = 100 * table["n"] / full

    out = {}
    for label, col in (("pairwise", "rel_pairwise"), ("simple", "rel_simple")):
        t = table.sort_values(col).reset_index(drop=True)
        t["rank"] = np.arange(1, len(t) + 1)
        rk = int(t.loc[t["model"] == MODEL_NAME, "rank"].iloc[0])
        out[label] = {"rank": rk, "of": len(t),
                      "value": float(t.loc[t["model"] == MODEL_NAME, col].iloc[0])}
        # among serious entrants only
        s = t[t["pct_complete"] >= 75].reset_index(drop=True)
        s["rank"] = np.arange(1, len(s) + 1)
        if (s["model"] == MODEL_NAME).any():
            out[label]["rank_complete"] = int(
                s.loc[s["model"] == MODEL_NAME, "rank"].iloc[0])
            out[label]["of_complete"] = len(s)
        print(f"\n--- ranked by {label} relative WIS "
              f"(harmattan is {rk} of {len(t)}) ---")
        show = t.head(16)
        print(f"{'rk':>3} {'model':<28} {'relWIS':>7} {'absWIS':>8} {'MAE':>8} "
              f"{'50%':>6} {'95%':>6} {'%done':>6}")
        for _, r in show.iterrows():
            mark = "  <<<" if r["model"] == MODEL_NAME else ""
            print(f"{r['rank']:>3} {r['model']:<28} {r[col]:>7.3f} "
                  f"{r['wis']:>8.2f} {r['mae']:>8.2f} {r['cov50']:>6.1f} "
                  f"{r['cov95']:>6.1f} {r['pct_complete']:>6.1f}{mark}")
        if not (show["model"] == MODEL_NAME).any():
            r = t[t["model"] == MODEL_NAME].iloc[0]
            print(f"...\n{r['rank']:>3} {r['model']:<28} {r[col]:>7.3f} "
                  f"{r['wis']:>8.2f} {r['mae']:>8.2f} {r['cov50']:>6.1f} "
                  f"{r['cov95']:>6.1f} {r['pct_complete']:>6.1f}  <<<")

    base_row = table[table["model"] == BASELINE].iloc[0]
    ens_row = table[table["model"] == "FluSight-ensemble"]
    out["summary"] = {
        "harmattan": mine,
        "baseline_wis": float(base_row["wis"]),
        "ensemble_wis": float(ens_row["wis"].iloc[0]) if len(ens_row) else None,
        "models_in_field": int(len(table)),
        "tasks": int(len(scored)),
        "config": cfg,
    }
    (ROOT / "benchmarks" / "holdout_rank.json").write_text(json.dumps(out, indent=1))
    table.sort_values("rel_pairwise").to_csv(
        ROOT / "benchmarks" / "holdout_field.csv", index=False)
    print(f"\n{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
