"""Every figure in the README, built by hand as SVG.

No plotting library. Each view is shaped around what it is actually about
rather than poured into a chart type, and each carries its own decoded key.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "assets"))

from palette import (BONE, BONE_DIM, CYAN, DUST_1, DUST_2, DUST_3, DUST_4,
                     FAN, GRID, GREEN, NIGHT_2, ROSE, SERIF, VIOLET, band,
                     circle, close, esc, header, key, line, path, polyline,
                     rect, text)

from harmattan import hub

OUT = ROOT / "assets"
MODEL = "harmattan"


# --------------------------------------------------------------------------
# 1. The revision threads
# --------------------------------------------------------------------------

def revision_data():
    ts = hub.load_time_series().drop_duplicates(
        ["as_of", "location", "target_end_date"], keep="last")
    s = ts[(ts["target_end_date"] >= "2025-11-15")
           & (ts["target_end_date"] <= "2026-04-30")].copy()
    s["lag"] = (s["as_of"] - s["target_end_date"]).dt.days // 7
    s = s[(s["lag"] >= 0) & (s["lag"] <= 8)]
    final = ts.sort_values("as_of").groupby(
        ["location", "target_end_date"])["observation"].last()
    idx = pd.MultiIndex.from_arrays([s["location"], s["target_end_date"]])
    s["final"] = final.reindex(idx).to_numpy()
    # A ratio against a final value of 3 is noise, not a revision.
    s = s[s["final"] >= 20]
    s["pct"] = 100 * s["observation"] / s["final"]
    return s


def fig_revision():
    s = revision_data()
    W, H = 1320, 740
    L, R, T, B = 96, 800, 178, 616
    lo, hi = 55.0, 106.0

    def X(lag):
        return L + (R - L) * lag / 8.0

    def Y(p):
        return B - (B - T) * (min(max(p, lo), hi) - lo) / (hi - lo)

    p = header(W, H, "The number moves after you have been graded on it",
               "Weekly flu hospital admissions, as first reported and as they "
               "finally settled. 1,040 week-jurisdiction threads, 2025-26 season.",
               kicker="HARMATTAN  /  WHAT A FORECASTER ACTUALLY SEES")

    # the band goes down first so the threads read on top of it
    q = s.groupby("lag")["pct"].agg(
        median="median",
        p10=lambda x: np.percentile(x, 10),
        p90=lambda x: np.percentile(x, 90)).reset_index()

    for pct in (60, 70, 80, 90, 100):
        y = Y(pct)
        p.append(line(L - 8, y, R, y, GRID, 1, 0.55,
                      dash=None if pct == 100 else "2 5"))
        p.append(text(L - 16, y + 4, f"{pct}%", 11, BONE_DIM, anchor="end"))
    p.append(text(L - 16, Y(100) - 16, "settled", 10, CYAN, anchor="end"))

    for lag in range(9):
        p.append(text(X(lag), B + 24, str(lag), 11, BONE_DIM, anchor="middle"))
    p.append(text((L + R) / 2, B + 46,
                  "weeks after the week ended", 11, BONE_DIM, anchor="middle"))

    # every thread, faint
    groups = s.sort_values("lag").groupby(["location", "target_end_date"])
    drawn = below = 0
    for _, g in groups:
        # Threads that start below the axis floor are truncated rather than
        # clamped: clamping piles them onto the bottom edge and invents a
        # straight line that is not in the data.
        pts = [(X(int(l)), Y(float(v)))
               for l, v in zip(g["lag"], g["pct"]) if v >= lo]
        if float(g["pct"].min()) < lo:
            below += 1
        if len(pts) < 2:
            continue
        p.append(polyline(pts, DUST_3, 0.7, 0.11))
        drawn += 1

    # p10 and p90 as boundaries rather than a fill: over a thousand
    # translucent threads, a shaded band just reads as more haze.
    for col, lab in (("p10", "1 week in 10 is below this"),
                     ("p90", "1 in 10 is above")):
        pts = [(X(l), Y(v)) for l, v in zip(q["lag"], q[col])]
        p.append(polyline(pts, DUST_1, 1.3, 0.62, dash="5 4"))
        p.append(text(R + 8, pts[-1][1] + 4, "p10" if col == "p10" else "p90",
                      10, DUST_1, opacity=0.8))

    med = [(X(l), Y(v)) for l, v in zip(q["lag"], q["median"])]
    p.append(polyline(med, DUST_1, 3.0, 1.0))
    for (x, y), v in zip(med, q["median"]):
        p.append(circle(x, y, 4.2, DUST_1))

    # the moment that matters
    x0 = X(0)
    p.append(line(x0, T - 26, x0, B + 8, ROSE, 1.4, 0.85, dash="4 4"))
    p.append(text(x0, T - 36, "you forecast from here", 12, ROSE, anchor="middle"))
    m0 = float(q.loc[q["lag"] == 0, "median"].iloc[0])
    p10 = float(q.loc[q["lag"] == 0, "p10"].iloc[0])
    p.append(circle(x0, Y(m0), 6.5, ROSE, 0.0, stroke=ROSE, stroke_width=2))
    p.append(rect(x0 + 20, Y(m0) + 14, 272, 23, NIGHT_2, 0.94, rx=3))
    p.append(text(x0 + 30, Y(m0) + 30,
                  f"median {m0:.1f}% of the eventual count", 12, DUST_1))
    p.append(rect(x0 + 12, Y(p10) + 6, 246, 20, NIGHT_2, 0.9, rx=3))
    p.append(text(x0 + 22, Y(p10) + 20,
                  f"worst tenth of weeks: below {p10:.0f}%", 11, BONE_DIM))

    # right column: the extreme case, told as numbers
    cx = R + 66
    p.append(text(cx, T - 26, "THE WORST ONE", 11, BONE_DIM, letter_spacing=2))
    ala = s[(s["location"] == "01")
            & (s["target_end_date"] == pd.Timestamp("2026-02-14"))].sort_values("lag")
    p.append(text(cx, T + 4, "Alabama", 20, BONE, family=SERIF))
    p.append(text(cx, T + 26, "week ending 14 Feb 2026", 11, BONE_DIM))
    if not ala.empty:
        first = float(ala["observation"].iloc[0])
        last = float(ala["final"].iloc[0])
        p.append(text(cx, T + 78, f"{first:.0f}", 46, ROSE, family=SERIF))
        p.append(text(cx + 66, T + 78, "first reported", 12, BONE_DIM))
        p.append(text(cx, T + 132, f"{last:.0f}", 46, CYAN, family=SERIF))
        p.append(text(cx + 92, T + 132, "settled", 12, BONE_DIM))
        p.append(text(cx, T + 164,
                      f"a factor of {last/max(first,1):.0f}", 12, BONE))

    p.append(text(cx, T + 230, "WHY IT MATTERS", 11, BONE_DIM, letter_spacing=2))
    for i, s_ in enumerate([
            "Hospitals report late, so the most",
            "recent week is always incomplete.",
            "A forecaster reading it straight sees",
            "a flatter curve than the real one and",
            "under-forecasts while flu is climbing.",
            "",
            "78% of cells were revised at all.",
            "74% of those revisions were upward."]):
        p.append(text(cx, T + 254 + i * 19, esc(s_), 12,
                      BONE if i > 5 else BONE_DIM))

    p.extend(key(96, H - 58, [
        (DUST_3, f"one week in one jurisdiction ({drawn:,} threads drawn"
                 + (f", {below} start below the axis)" if below else ")")),
        (DUST_1, "10th and 90th percentile of threads (dashed)"),
        (DUST_1, "median thread"),
    ]))
    p.append(text(W - 38, H - 22,
                  "source: CDC FluSight hub target-data/time-series.csv, "
                  "96 dated vintages", 10, BONE_DIM, anchor="end"))
    (OUT / "revision.svg").write_text(close(p))
    print(f"revision.svg  {drawn:,} threads, lag-0 median {m0:.1f}%")





# --------------------------------------------------------------------------
# 2. The beam: what a forecast actually looked like, week after week
# --------------------------------------------------------------------------

STATE_NAMES = {"06": "California", "48": "Texas", "36": "New York",
               "12": "Florida", "01": "Alabama", "17": "Illinois"}


def fig_season(states=("06", "48", "36", "12")):
    h = pd.read_parquet(ROOT / "benchmarks" / "holdout_scores.parquet")
    truth = hub.load_oracle()
    W, H = 1320, 1010
    p = header(W, H, "Every forecast, and where it landed",
               "Each beam is one Wednesday's forecast reaching four weeks "
               "forward. The 2025-26 season, never seen during development.",
               kicker="HARMATTAN  /  THE HOLDOUT SEASON")

    cols, rows_n = 2, 2
    pw, ph = 560, 300
    x0s, y0s = 96, 178
    gapx, gapy = 60, 96

    for i, loc in enumerate(states):
        cx = x0s + (i % cols) * (pw + gapx)
        cy = y0s + (i // cols) * (ph + gapy)
        g = h[h["location"] == loc].copy()
        if g.empty:
            continue
        obs = truth[truth["location"] == loc]
        obs = obs[(obs["target_end_date"] >= "2025-11-15")
                  & (obs["target_end_date"] <= "2026-06-06")].sort_values("target_end_date")
        weeks = list(obs["target_end_date"])
        if not weeks:
            continue
        wmin, wmax = min(weeks), max(weeks)
        span = max((wmax - wmin).days, 1)
        col0 = "observation" if "observation" in obs else "observed"
        peak = float(obs[col0].max())
        # The upper tail of the predictive distribution runs far past the real
        # peak (New York's 95th percentile reaches roughly 11,000 against a
        # true peak near 3,000). Scaling to it would flatten the curve this
        # figure exists to show, so the panel is capped and the clipping is
        # stated rather than hidden.
        ymax = min(float(g["0.95"].max()), peak * 2.2) * 1.06
        clipped = float(g["0.95"].max()) > ymax

        def X(d):
            return cx + pw * ((pd.Timestamp(d) - wmin).days / span)

        def Y(v):
            return cy + ph - ph * (min(max(v, 0.0), ymax) / ymax)

        p.append(rect(cx, cy, pw, ph, NIGHT_2, 0.45, rx=3))
        raw = ymax / 4.0
        mag = 10 ** int(np.floor(np.log10(max(raw, 1))))
        step = mag * min([m for m in (1, 2, 2.5, 5, 10) if mag * m >= raw])
        v = step
        while v < ymax:
            p.append(line(cx, Y(v), cx + pw, Y(v), GRID, 1, 0.45, dash="2 6"))
            p.append(text(cx - 8, Y(v) + 4, f"{v:,.0f}", 9, BONE_DIM,
                          anchor="end"))
            v += step

        # the beams
        for ref, gg in g.groupby("reference_date"):
            gg = gg.sort_values("horizon")
            if len(gg) < 2:
                continue
            xs = [X(pd.Timestamp(ref) + pd.Timedelta(weeks=int(hh)))
                  for hh in gg["horizon"]]
            for (qa, qb), alpha in ((("0.05", "0.95"), 0.13),
                                    (("0.25", "0.75"), 0.18)):
                p.append(band([(x, Y(v)) for x, v in zip(xs, gg[qb])],
                              [(x, Y(v)) for x, v in zip(xs, gg[qa])],
                              DUST_2, alpha))
            miss = float(gg["over"].sum()) > float(gg["under"].sum())
            colour = ROSE if miss else DUST_1
            p.append(polyline([(x, Y(v)) for x, v in zip(xs, gg["median"])],
                              colour, 1.4, 0.75))

        # the truth, on top
        p.append(polyline([(X(d), Y(v)) for d, v in
                           zip(obs["target_end_date"], obs[col0])],
                          CYAN, 2.6, 1.0))
        if clipped:
            p.append(text(cx + pw - 6, cy + 16,
                          "forecast intervals continue above this panel",
                          9, DUST_3, anchor="end", style="italic"))

        wis_here = float(g["wis"].mean())
        p.append(text(cx, cy - 14, STATE_NAMES.get(loc, loc), 17, BONE,
                      family=SERIF))
        p.append(text(cx + pw, cy - 14, f"mean WIS {wis_here:,.1f}", 11,
                      BONE_DIM, anchor="end"))
        for d in pd.date_range(wmin, wmax, freq="MS"):
            if X(d) < cx or X(d) > cx + pw:
                continue
            p.append(text(X(d), cy + ph + 18, d.strftime("%b"), 10, BONE_DIM,
                          anchor="middle"))

    p.extend(key(96, H - 78, [
        (CYAN, "what actually happened"),
        (DUST_1, "a week's forecast, median path (four weeks forward)"),
        (ROSE, "the same, on weeks the forecast came in too high"),
        (DUST_2, "50% and 90% forecast intervals"),
    ]))
    p.append(text(W - 38, H - 22,
                  "27 weekly forecasts per jurisdiction, horizons 0 to 3, "
                  "scored against final NHSN data", 10, BONE_DIM, anchor="end"))
    (OUT / "season.svg").write_text(close(p))
    print(f"season.svg  {len(states)} panels")





# --------------------------------------------------------------------------
# 3. The field: 59 models, one season, one axis
# --------------------------------------------------------------------------

def fig_field():
    f = pd.read_csv(ROOT / "benchmarks" / "holdout_field.csv")
    W, H = 1320, 900
    L, R, T, B = 160, 1150, 200, 600
    lo, hi = 0.35, 1.85

    def X(v):
        return L + (R - L) * (min(max(v, lo), hi) - lo) / (hi - lo)

    def Y(pct):
        return B - (B - T) * min(max(pct, 0), 100) / 100.0

    p = header(W, H, "The field, and where I landed in it",
               "Every model that forecast the 2025-26 season, scored by my own "
               "implementation of the weighted interval score on identical tasks.",
               kicker="HARMATTAN  /  59 MODELS, ONE SEASON")

    for v in (0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8):
        p.append(line(X(v), T - 10, X(v), B, GRID, 1,
                      0.85 if v == 1.0 else 0.5,
                      dash=None if v == 1.0 else "2 6"))
        p.append(text(X(v), B + 24, f"{v:.1f}", 11, BONE_DIM, anchor="middle"))
    p.append(text(X(1.0), T - 20, "the CDC baseline sits here", 11, VIOLET,
                  anchor="middle"))
    p.append(text((L + R) / 2, B + 50,
                  "relative WIS: mean error as a fraction of the baseline's "
                  "(left is better)", 11, BONE_DIM, anchor="middle"))
    for pct in (0, 25, 50, 75, 100):
        p.append(line(L - 6, Y(pct), L, Y(pct), GRID, 1, 0.6))
        p.append(text(L - 12, Y(pct) + 4, f"{pct}%", 11, BONE_DIM, anchor="end"))
    p.append(text(L - 12, T - 34, "share of the season", 11, BONE_DIM,
                  anchor="end"))
    p.append(text(L - 12, T - 18, "actually forecast", 11, BONE_DIM, anchor="end"))

    # Labels are placed with a leader line to a clear spot rather than sitting
    # on top of the dots, because the interesting models cluster tightly.
    labelled = {
        "harmattan": (0, 92), "FluSight-baseline": (58, -34),
        "FluSight-ensemble": (-118, -44), "UMass-flusion": (118, -62),
        "CMU-TimeSeries": (-150, -60), "Epistorm-Ensemble_Flu": (10, -30),
        "JHU_CSSE-CSSE_Ensemble": (96, 20),
    }
    for _, r in f.sort_values("pct_complete").iterrows():
        me = r["model"] == MODEL
        x, y = X(r["rel_simple"]), Y(r["pct_complete"])
        size = 4 + 7 * (r["pct_complete"] / 100.0)
        if me:
            p.append(circle(x, y, size + 8, CYAN, 0.16))
            p.append(circle(x, y, size, CYAN, 1.0, stroke=BONE, stroke_width=1.6))
        else:
            col = VIOLET if r["model"].startswith("FluSight-") else DUST_2
            p.append(circle(x, y, size, col, 0.7))
        off = labelled.get(r["model"])
        if off:
            lx, ly = x + off[0], y + off[1]
            p.append(line(x, y, lx, ly + (5 if off[1] < 0 else -5),
                          CYAN if me else BONE_DIM, 0.8, 0.45))
            p.append(text(lx, ly, esc(r["model"]), 10.5,
                          CYAN if me else BONE, anchor="middle",
                          weight="bold" if me else "normal"))

    me = f[f["model"] == MODEL].iloc[0]
    rank = int((f["rel_simple"] < me["rel_simple"]).sum()) + 1
    by, bx0 = 726, 160
    p.append(rect(bx0 - 18, by - 44, 1010, 104, NIGHT_2, 0.7, rx=4))
    bits = [
        ("RELATIVE WIS", f"{me['rel_simple']:.3f}",
         "9.1% less error than the baseline"),
        ("RANK", f"{rank} of {len(f)}", "on the metric shown"),
        ("SEASON FORECAST", "100%", "all 27 weeks, all 52 places"),
        ("95% COVERAGE", f"{me['cov95']:.1f}%", "nominal is 95"),
    ]
    for i, (k, v, note) in enumerate(bits):
        bx = bx0 + i * 250
        p.append(text(bx, by - 22, k, 10, BONE_DIM, letter_spacing=1.4))
        p.append(text(bx, by + 12, v, 26, CYAN, family=SERIF))
        p.append(text(bx, by + 38, note, 10.5, BONE_DIM))

    p.extend(key(160, H - 58, [
        (CYAN, "harmattan"),
        (VIOLET, "the CDC's own baseline and ensembles"),
        (DUST_2, "everyone else (dot size = share of season forecast)"),
    ], gap=15))
    p.append(text(W - 38, H - 22,
                  "models low on the vertical axis forecast only part of the "
                  "season; a few weeks of easy forecasts buys a flattering "
                  "score", 10, BONE_DIM, anchor="end"))
    (OUT / "field.svg").write_text(close(p))
    print(f"field.svg  {len(f)} models, harmattan rel {me['rel_simple']:.3f} "
          f"rank {rank}")


# --------------------------------------------------------------------------
# 4. The anatomy: why a score is what it is
# --------------------------------------------------------------------------

def fig_anatomy():
    f = pd.read_csv(ROOT / "benchmarks" / "holdout_field.csv")
    f = f[f["pct_complete"] >= 75].copy()
    f = f.sort_values("wis").head(14)
    f = pd.concat([f, pd.read_csv(ROOT / "benchmarks" / "holdout_field.csv")
                   .query("model == @MODEL")]).drop_duplicates("model")
    f = f.sort_values("wis").reset_index(drop=True)

    W = 1320
    row_h, top = 40, 220
    H = top + len(f) * row_h + 150
    L, R = 300, 1180
    scale = float(f[["sharpness", "under", "over"]].sum(axis=1).max())

    p = header(W, H, "Where the score comes from",
               "Weighted interval score splits exactly into what you paid for "
               "vagueness and what you paid for being wrong, in each direction.",
               kicker="HARMATTAN  /  ANATOMY OF A FORECAST SCORE")

    p.append(text(L, top - 34, "PAID FOR WIDTH", 10, DUST_2, letter_spacing=1.6))
    p.append(text(L + 250, top - 34, "OVERPREDICTION (too high)", 10, ROSE,
                  letter_spacing=1.4))
    p.append(text(L + 500, top - 34, "UNDERPREDICTION (too low)", 10, VIOLET,
                  letter_spacing=1.4))

    for i, r in f.iterrows():
        y = top + i * row_h
        me = r["model"] == MODEL
        p.append(text(L - 16, y + 15, esc(r["model"]), 12,
                      CYAN if me else BONE, anchor="end",
                      weight="bold" if me else "normal"))
        x = L
        for col, colour in (("sharpness", DUST_2), ("over", ROSE),
                            ("under", VIOLET)):
            w = (R - L) * float(r[col]) / scale
            p.append(rect(x, y, w, 21, colour, 0.95 if me else 0.62, rx=1.5))
            if w > 40:
                p.append(text(x + w / 2, y + 15, f"{r[col]:.0f}", 10.5,
                              "#141B2E", anchor="middle"))
            x += w
        p.append(text(x + 10, y + 15, f"{r['wis']:.1f}", 11.5,
                      CYAN if me else BONE_DIM))
        if me:
            p.append(rect(L - 290, y - 4, 1470, 29, CYAN, 0.06, rx=3))

    mine = f[f["model"] == MODEL].iloc[0]
    best = f.iloc[0]
    ny = top + len(f) * row_h + 32
    p.append(text(L - 16, ny + 14, "WHAT THIS SAYS", 10, BONE_DIM,
                  anchor="end", letter_spacing=1.6))
    lines = [
        f"I pay {mine['over']:.0f} for forecasting too high against "
        f"{best['over']:.0f} for {best['model']}: the model overshoots, and it "
        f"overshoots hardest on the way down from the peak.",
        f"The leaders are not merely sharper. They are sharper and less often "
        f"wrong in the same direction, which is the only way to win a proper "
        f"score.",
    ]
    for j, s_ in enumerate(lines):
        p.append(text(L, ny + 14 + j * 20, esc(s_), 12, BONE_DIM))

    p.append(text(W - 38, H - 24,
                  "mean per forecast over 5,616 tasks; the three parts sum to "
                  "WIS exactly (checked to 3e-14 in tests)", 10, BONE_DIM,
                  anchor="end"))
    (OUT / "anatomy.svg").write_text(close(p))
    print(f"anatomy.svg  {len(f)} models")





# --------------------------------------------------------------------------
# 5. The reliability comb: calibration at all 23 levels, not just two
# --------------------------------------------------------------------------

QCOLS = ["0.01", "0.025", "0.05", "0.1", "0.15", "0.2", "0.25", "0.3", "0.35",
         "0.4", "0.45", "0.5", "0.55", "0.6", "0.65", "0.7", "0.75", "0.8",
         "0.85", "0.9", "0.95", "0.975", "0.99"]


def _pit(frame, y_col="observed"):
    """Empirical fraction of observations at or below each predicted quantile."""
    y = frame[y_col].to_numpy(dtype=np.float64)[:, None]
    q = frame[QCOLS].to_numpy(dtype=np.float64)
    return (y <= q).mean(axis=0)


def _competitor_pit(team):
    import os
    d = ROOT / "data" / "hub" / "model-output" / team
    if not d.is_dir():
        return None
    rows = [hub.read_submission(d / f) for f in sorted(os.listdir(d))
            if f[:7] in ("2025-11", "2025-12", "2026-01", "2026-02",
                         "2026-03", "2026-04", "2026-05")]
    rows = [r for r in rows if r is not None]
    if not rows:
        return None
    sub = pd.concat(rows, ignore_index=True)
    sub = sub[(sub["horizon"].between(0, 3)) & (sub["location"] != "US")
              & (sub["reference_date"] <= "2026-05-23")]
    m = sub.merge(hub.load_oracle(), on=["target_end_date", "location"])
    q = np.sort(m[[round(float(c), 6) for c in QCOLS]].to_numpy(float), axis=1)
    y = m["observed"].to_numpy(float)[:, None]
    return (y <= q).mean(axis=0)


def fig_comb():
    h = pd.read_parquet(ROOT / "benchmarks" / "holdout_scores.parquet")
    levels = np.array([float(c) for c in QCOLS])

    W, H = 1320, 880
    L, R, T, B = 130, 1030, 210, 560
    p = header(W, H, "Calibration, at all twenty-three levels",
               "A proper score rewards honesty about uncertainty. If the 30th "
               "percentile is right, 30% of outcomes fall below it.",
               kicker="HARMATTAN  /  THE RELIABILITY COMB")

    mid = (T + B) / 2
    span = (B - T) / 2

    def X(lv):
        return L + (R - L) * lv

    def Y(dev):
        return mid - span * max(min(dev / 0.16, 1.0), -1.0)

    for d in (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15):
        y = Y(d)
        p.append(line(L - 10, y, R, y, GRID if d else BONE_DIM, 1,
                      0.9 if d == 0 else 0.45, dash=None if d == 0 else "2 6"))
        p.append(text(L - 18, y + 4, f"{d:+.0%}" if d else "0", 10,
                      BONE_DIM, anchor="end"))
    p.append(text(L - 18, T - 22, "too many outcomes", 10, ROSE, anchor="end"))
    p.append(text(L - 18, T - 8, "below this quantile", 10, ROSE, anchor="end"))
    p.append(text(L - 18, B + 20, "too few", 10, CYAN, anchor="end"))

    pit = _pit(h)
    for lv, emp in zip(levels, pit):
        dev = emp - lv
        x, y = X(lv), Y(dev)
        p.append(line(x, Y(0), x, y, ROSE if dev > 0 else CYAN, 3.0, 0.85))
        p.append(circle(x, y, 4.0, ROSE if dev > 0 else CYAN))
    for lv in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
        p.append(text(X(lv), B + 44, f"{lv:g}", 10.5, BONE_DIM, anchor="middle"))
    p.append(text((L + R) / 2, B + 68, "nominal quantile level", 11, BONE_DIM,
                  anchor="middle"))

    # reference models, drawn as thin lines so the comb stays the subject
    refs = []
    for team, colour in (("FluSight-baseline", VIOLET),
                         ("CMU-TimeSeries", DUST_1)):
        pp = _competitor_pit(team)
        if pp is None:
            continue
        refs.append((team, colour))
        p.append(polyline([(X(lv), Y(e - lv)) for lv, e in zip(levels, pp)],
                          colour, 1.6, 0.8, dash="4 3"))

    # what it means, in numbers
    worst_i = int(np.argmax(np.abs(pit - levels)))
    stats = [
        ("50% interval", f"{100*(pit[16]-pit[6]):.1f}%", "should hold 50%"),
        ("95% interval", f"{100*(pit[21]-pit[1]):.1f}%", "should hold 95%"),
        ("largest miss", f"{100*abs(pit[worst_i]-levels[worst_i]):.1f} pts",
         f"at the {levels[worst_i]:g} quantile"),
        ("median level", f"{100*pit[11]:.1f}%", "should be 50%"),
    ]
    by = 716
    p.append(rect(L - 22, by - 44, 900, 96, NIGHT_2, 0.7, rx=4))
    for i, (k, v, note) in enumerate(stats):
        bx = L + i * 224
        p.append(text(bx, by - 20, k.upper(), 10, BONE_DIM, letter_spacing=1.3))
        p.append(text(bx, by + 12, v, 24, CYAN, family=SERIF))
        p.append(text(bx, by + 34, note, 10, BONE_DIM))

    p.extend(key(1070, T + 10, [
        (ROSE, "forecast too high here"),
        (CYAN, "forecast too low here"),
    ] + [(c, t) for t, c in refs], gap=18))
    p.append(text(1070, T + 108, "Read the comb as a signature:", 10.5, BONE))
    for i, s_ in enumerate([
            "teeth leaning one way mean a",
            "biased median; teeth flaring at",
            "both ends mean intervals that",
            "are too narrow to be believed."]):
        p.append(text(1070, T + 126 + i * 16, esc(s_), 10.5, BONE_DIM))

    p.append(text(W - 38, H - 22,
                  "5,616 forecasts, 2025-26 holdout, scored against final "
                  "NHSN data", 10, BONE_DIM, anchor="end"))
    (OUT / "comb.svg").write_text(close(p))
    print(f"comb.svg  median level {100*pit[11]:.1f}%, "
          f"50% interval holds {100*(pit[16]-pit[6]):.1f}%")





# --------------------------------------------------------------------------
# 6. The lag: a trend model is always a step behind the curve
# --------------------------------------------------------------------------

def fig_lag():
    h = pd.read_parquet(ROOT / "benchmarks" / "holdout_scores.parquet")
    t = hub.load_oracle().sort_values(["location", "target_end_date"]).copy()
    t["prev"] = t.groupby("location")["observed"].shift(1)
    t["phase"] = np.where(t["observed"] > t["prev"], "rising", "falling")
    h = h.assign(target_end_date=h["reference_date"]
                 + pd.to_timedelta(h["horizon"] * 7, unit="D"))
    m = h.merge(t[["location", "target_end_date", "phase"]],
                on=["location", "target_end_date"], how="left")
    g = m.groupby(["phase", "horizon"])[["over", "under"]].mean()

    W, H = 1320, 906
    mid = 660
    T = 262
    row_h, grp_gap = 46, 74
    # scaled so the largest bar (underprediction, 3 weeks ahead on a rising
    # week) reaches the right margin and no further
    worst = float(g[["over", "under"]].to_numpy().max())
    scale = (W - mid - 150) / worst

    p = header(W, H, "Always a step behind the curve",
               "The same model under-forecasts while flu is climbing and "
               "over-forecasts while it recedes, and both get worse the "
               "further ahead it looks.",
               kicker="HARMATTAN  /  WHERE THE MODEL IS WRONG, AND WHICH WAY")

    p.append(text(mid - 24, T - 60, "FORECAST TOO HIGH", 11, ROSE,
                  anchor="end", letter_spacing=1.6))
    p.append(text(mid + 24, T - 60, "FORECAST TOO LOW", 11, VIOLET,
                  letter_spacing=1.6))
    p.append(text(mid, T - 38, "penalty paid, mean WIS points per forecast",
                  10.5, BONE_DIM, anchor="middle"))
    p.append(line(mid, T - 26, mid, T + 2 * (4 * row_h) + grp_gap + 14,
                  BONE_DIM, 1.2, 0.6))

    for gi, phase in enumerate(("rising", "falling")):
        y0 = T + gi * (4 * row_h + grp_gap)
        label = ("weeks when admissions were RISING"
                 if phase == "rising" else
                 "weeks when admissions were FALLING")
        p.append(text(96, y0 - 24, label, 12.5, BONE, letter_spacing=1.2))
        n = int((m["phase"] == phase).sum())
        p.append(text(96, y0 - 7, f"{n:,} forecasts", 10.5, BONE_DIM))
        for hz in range(4):
            y = y0 + hz * row_h + 4
            over = float(g.loc[(phase, hz), "over"])
            under = float(g.loc[(phase, hz), "under"])
            p.append(text(mid - 380, y + 17,
                          f"{hz} week{'s' if hz != 1 else ''} ahead", 11,
                          BONE_DIM, anchor="end"))
            p.append(rect(mid - over * scale, y, over * scale, 22, ROSE,
                          0.85, rx=1.5))
            p.append(rect(mid, y, under * scale, 22, VIOLET, 0.85, rx=1.5))
            if over * scale > 34:
                p.append(text(mid - over * scale + 8, y + 16, f"{over:.0f}",
                              10.5, "#141B2E"))
            else:
                p.append(text(mid - over * scale - 6, y + 16, f"{over:.0f}",
                              10.5, ROSE, anchor="end"))
            if under * scale > 34:
                p.append(text(mid + under * scale - 8, y + 16, f"{under:.0f}",
                              10.5, "#141B2E", anchor="end"))
            else:
                p.append(text(mid + under * scale + 6, y + 16, f"{under:.0f}",
                              10.5, VIOLET))

    ny = T + 2 * (4 * row_h) + grp_gap + 54
    p.append(rect(82, ny - 26, 1200, 116, NIGHT_2, 0.62, rx=4))
    p.append(text(104, ny - 4, "WHY THIS HAPPENS", 10.5, BONE_DIM,
                  letter_spacing=1.6))
    for i, s_ in enumerate([
            "The forecast is the last observed level carried forward along a damped trend. Damping is what stops the model",
            "chasing a rise straight through the peak, and it is also what makes it late: too low on the way up, too slow to",
            "come down afterwards. Two of the training seasons show the same signature, so this is the mechanism, not the season.",
            "It compounds with horizon because the damped trend is applied once per week ahead."]):
        p.append(text(104, ny + 18 + i * 19, esc(s_), 11.5, BONE_DIM))

    p.append(text(96, H - 18,
                  "5,616 forecasts, 2025-26 holdout; phase from whether the "
                  "target week rose or fell against the week before",
                  10, BONE_DIM))
    (OUT / "lag.svg").write_text(close(p))
    print(f"lag.svg  rising under {g.loc[('rising',3),'under']:.0f}, "
          f"falling over {g.loc[('falling',3),'over']:.0f}")


FIGURES = [fig_revision, fig_season, fig_field, fig_anatomy, fig_comb, fig_lag]


if __name__ == "__main__":
    import sys
    want = sys.argv[1:]
    for f in FIGURES:
        if not want or f.__name__.replace("fig_", "") in want:
            f()
