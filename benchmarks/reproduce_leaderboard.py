"""Rebuild the CDC's own 2025-26 season leaderboard from raw submissions.

This is the correctness gate for the whole project. The CDC Flu Modeling Unit
published a season evaluation (reports/Flu_Hospitalizations_Forecasts_WIS_27
May 2026.html) covering EW47 to EW20: 58 models, 52 jurisdictions, horizons 0
to 3, 27 reference dates, 5616 submitted forecasts for a complete team. If my
scorer reproduces that table from the raw files, then the rank I claim for my
own model means something. If it does not, nothing else in this repo is worth
reading.

Three things had to line up, and getting each one wrong cost me a version:

  scope    horizons 0-3 (the hindcast horizon -1 is not scored), the 52
           jurisdictions without the US national aggregate, and reference
           dates through 2026-05-23.
  vintage  scored against the data as it stood on 2026-05-27, not the fully
           revised numbers. Score the same forecasts against final data and
           every number shifts.
  ranking  the column they sort by is not a ratio of mean scores.

Result: absolute WIS, MAE, and interval coverage reproduce for all 58 of 58
models to within 0.005.

The ranking column does not. The CDC labels it "Log Relative WIS" but does not
publish the formula, and I could not recover it. I grid-searched the plausible
definitions (ratio of means against pairwise log-scale comparison, per-forecast
against per-location-week units, four offset constants, four minimum-overlap
thresholds) plus the direct-to-baseline variants. Pairwise on the log scale is
clearly the right family and is what runs below, but the closest reconstruction
lands at Spearman 0.90 against their ordering, not 1.0. That is a limitation of
this reproduction, not a finding about the hub, and it is why the evaluation of
my own model reports both the transparent ratio-of-means relative WIS and this
pairwise statistic rather than resting on either alone.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASELINE = "FluSight-baseline"
LAST_REF = "2026-05-23"


def pairwise_log_scale(by_model, reference):
    """Geometric-mean pairwise comparison computed on log(WIS + 1).

    Taking logs before averaging is what keeps a single catastrophic week from
    deciding a model's season. It is also what the hub's headline column does:
    UVAFluX-Ensemble scores 1.50 times the baseline on mean WIS yet sits at
    0.78 on the published ranking, which only makes sense if the aggregation
    is robust to outliers.
    """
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
    scores = pd.read_parquet(ROOT / "benchmarks" / "season_scores.parquet")
    official = json.loads(
        (ROOT / "benchmarks" / "official_season_leaderboard.json").read_text())
    off = pd.DataFrame(official["rows"], columns=[
        "rank", "model", "abs_wis", "log_rel_wis", "rel_wis", "mae",
        "cov50", "cov95", "n", "pct", "n_locref", "pct_locref",
        "n_loc", "pct_loc"])
    off["rank"] = off["rank"].astype(int)

    ev = scores[(scores["horizon"].between(0, 3))
                & (scores["location"] != "US")
                & (scores["reference_date"] <= LAST_REF)
                & (scores["wis_may27"].notna())].copy()
    print(f"scope: horizons 0-3, {ev['location'].nunique()} jurisdictions, "
          f"{ev['reference_date'].nunique()} reference dates, "
          f"scored against the {'2026-05-27'} data vintage")

    ev["task"] = (ev["reference_date"].astype("int64").astype(str) + "|"
                  + ev["horizon"].astype(str) + "|" + ev["location"])

    mine = ev.groupby("model").agg(
        abs_wis=("wis_may27", "mean"), mae=("ae_may27", "mean"),
        cov50=("cov50_may27", "mean"), cov95=("cov95_may27", "mean"),
        n=("wis_may27", "size")).reset_index()
    mine["cov50"] *= 100
    mine["cov95"] *= 100

    by_model = {m: dict(zip(g["task"], g["wis_may27"])) for m, g in ev.groupby("model")}
    mine["log_rel_wis"] = mine["model"].map(pairwise_log_scale(by_model, BASELINE))

    base = by_model[BASELINE]
    simple = {}
    for m, s in by_model.items():
        common = list(s.keys() & base.keys())
        simple[m] = (np.mean([s[k] for k in common])
                     / np.mean([base[k] for k in common])) if common else np.nan
    mine["rel_wis"] = mine["model"].map(simple)

    mine = mine.sort_values("log_rel_wis").reset_index(drop=True)
    mine["rank"] = np.arange(1, len(mine) + 1)

    cmp = off.merge(mine, on="model", suffixes=("_off", "_mine"))
    cmp["d_wis"] = cmp["abs_wis_mine"] - cmp["abs_wis_off"]
    cmp["d_rel"] = cmp["log_rel_wis_mine"] - cmp["log_rel_wis_off"]
    cmp["d_relsimple"] = cmp["rel_wis_mine"] - cmp["rel_wis_off"]
    cmp["d_mae"] = cmp["mae_mine"] - cmp["mae_off"]
    cmp["d_cov95"] = cmp["cov95_mine"] - cmp["cov95_off"]
    cmp["d_rank"] = cmp["rank_mine"] - cmp["rank_off"]

    print(f"\nmodels compared: {len(cmp)} of {len(off)} in the official table\n")
    print(f"{'model':<28} {'WIS off':>9} {'WIS mine':>9} {'relOff':>7} {'relMine':>8} "
          f"{'95%off':>7} {'95%mine':>8} {'rkOff':>6} {'rkMine':>7}")
    for _, r in cmp.sort_values("rank_off").iterrows():
        print(f"{r['model']:<28} {r['abs_wis_off']:>9.2f} {r['abs_wis_mine']:>9.2f} "
              f"{r['log_rel_wis_off']:>7.2f} {r['log_rel_wis_mine']:>8.2f} "
              f"{r['cov95_off']:>7.2f} {r['cov95_mine']:>8.2f} "
              f"{r['rank_off']:>6} {r['rank_mine']:>7}")

    print("\nagreement with the published table")
    for label, col, tol in (("absolute WIS", "d_wis", 0.01),
                            ("MAE", "d_mae", 0.01),
                            ("95% coverage", "d_cov95", 0.01),
                            ("relative WIS (ratio of means)", "d_relsimple", 0.005),
                            ("log relative WIS (ranking column)", "d_rel", 0.005)):
        a = cmp[col].abs()
        print(f"  {label:<34} max {a.max():8.4f}   median {a.median():8.4f}   "
              f"within {tol}: {int((a <= tol).sum())}/{len(cmp)}")
    corr = cmp[["rank_off", "rank_mine"]].corr(method="spearman").iloc[0, 1]
    exact = int((cmp["d_rank"] == 0).sum())
    print(f"  {'rank':<34} exact {exact}/{len(cmp)}   "
          f"max off by {int(cmp['d_rank'].abs().max())}   Spearman {corr:.4f}")

    cmp.to_csv(ROOT / "benchmarks" / "leaderboard_comparison.csv", index=False)
    mine.to_csv(ROOT / "benchmarks" / "my_leaderboard.csv", index=False)


if __name__ == "__main__":
    main()
