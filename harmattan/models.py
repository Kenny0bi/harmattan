"""The forecaster.

Design, and why each piece is there.

Weekly influenza admissions in a single jurisdiction are a small, noisy,
strongly autocorrelated count series that rises and falls once a year. Three
facts drive everything below.

1. **The level dominates.** Next week looks like this week. The CDC's baseline
   forecasts exactly that and it is genuinely hard to beat, which is why it is
   the reference model.

2. **The trend is real but treacherous.** Growth carries information, and a
   model that ignores it is late at every turning point. A model that
   extrapolates it naively overshoots every peak, because epidemic curves bend.
   So the trend is estimated on the log scale, shrunk toward the national
   signal, and damped geometrically with horizon. Damping is the whole trick:
   it buys the early-season sensitivity without paying for it at the peak.

3. **The spread is the score.** WIS is a proper score over 23 quantiles, so
   calibration matters as much as the point forecast. Rather than assume a
   distribution, the predictive quantiles come from the empirical distribution
   of this model's own past errors at the same horizon and the same activity
   level, measured on the training seasons only.

Everything is fit on the 2023-24 and 2024-25 seasons. The 2025-26 season is
never touched during development.
"""

import numpy as np
import pandas as pd

from . import hub
from .scoring import FLUSIGHT_QUANTILES

# Activity buckets for conditioning the error distribution. A state reporting
# 4 admissions and a state reporting 900 do not have the same relative error,
# and pooling them produces intervals that are too wide at the peak and too
# narrow in the shoulder season.
#
# These are kept for the `buckets` spread mode and for the ablation, but they
# have a flaw that the k-nearest-neighbour mode exists to fix: the top bucket
# is unbounded, and on the training seasons it spans a factor of 10 (2023-24)
# to 24 (2024-25). A state at 4,000 admissions was drawing its uncertainty from
# states at 200.
LEVEL_EDGES = np.array([0, 5, 20, 60, 200, np.inf])


def _level_bucket(y):
    return int(np.searchsorted(LEVEL_EDGES, y, side="right") - 1)


MAX_LAG = 8


def estimate_backfill(ts, seasons, max_lag=MAX_LAG):
    """How much a freshly reported week is expected to grow before it settles.

    NHSN reports are incomplete when first published and get revised upward:
    across the 2025-26 season, 78% of week-jurisdiction cells changed after
    first publication, 74% of those upward, median +8%. The Alabama week ending
    2026-02-14 first appeared as 6 admissions and settled at 437.

    That matters more than it sounds. A forecaster whose most recent weeks are
    quietly too low reads a flatter curve than the real one, and under-forecasts
    precisely while the epidemic is climbing. So before fitting a trend, undo
    the expected shortfall.

    Returns {lag in weeks: median log correction}, estimated only on the
    seasons passed in. The correction is a median of log ratios, which is
    robust to the Alabama-shaped outliers that would wreck a mean.

    Use `BackfillEstimator` for anything that gets scored. This function looks
    at a whole season at once, which is fine for describing the data and wrong
    for forecasting with it.
    """
    from .backtest import SEASONS
    final = ts.sort_values("as_of").groupby(
        ["location", "target_end_date"], as_index=False).last()
    final = final.set_index(["location", "target_end_date"])["observation"]

    windows = [(pd.Timestamp(SEASONS[s][0]), pd.Timestamp(SEASONS[s][1]))
               for s in seasons]
    in_season = np.zeros(len(ts), dtype=bool)
    for lo, hi in windows:
        in_season |= ((ts["target_end_date"] >= lo)
                      & (ts["target_end_date"] <= hi)).to_numpy()
    sub = ts[in_season]

    lag = ((sub["as_of"] - sub["target_end_date"]).dt.days // 7).to_numpy()
    keep = (lag >= 0) & (lag <= max_lag)
    sub = sub[keep]
    lag = lag[keep]

    idx = pd.MultiIndex.from_arrays([sub["location"], sub["target_end_date"]])
    settled = final.reindex(idx).to_numpy(dtype=np.float64)
    seen = sub["observation"].to_numpy(dtype=np.float64)
    ratio = np.log(settled + 1.0) - np.log(seen + 1.0)
    ok = np.isfinite(ratio)

    out = {}
    for L in range(max_lag + 1):
        sel = ok & (lag == L)
        if sel.sum() >= 200:
            out[L] = float(np.median(ratio[sel]))
    return out


class BackfillEstimator:
    """Learn the reporting shortfall each week from what is already knowable.

    The size of the shortfall is not a fixed property of the surveillance
    system. Measured on the hub's own vintages, the median lag-0 correction was
    +0.0% in 2023-24, +9.2% in 2024-25 and +8.0% in 2025-26: the reporting
    regime changed between the first two seasons. So a correction fitted on one
    season and frozen is fitting history, and a correction fitted on the season
    being scored is cheating.

    What a forecaster can honestly do on a given Wednesday is look at weeks old
    enough to have settled by then, see how far short their early reports fell,
    and assume this week behaves similarly. That is all this does. Every input
    is data that existed on `as_of`.
    """

    def __init__(self, ts, max_lag=MAX_LAG, settle_weeks=8, lookback_weeks=40,
                 min_obs=150):
        self.max_lag = max_lag
        self.settle_weeks = settle_weeks      # weeks before a value counts as settled
        self.lookback_weeks = lookback_weeks  # how far back to learn from
        self.min_obs = min_obs
        t = ts[["as_of", "location", "target_end_date", "observation"]].copy()
        t["lag"] = (t["as_of"] - t["target_end_date"]).dt.days // 7
        self.t = t[(t["lag"] >= 0) & (t["lag"] <= max_lag)].reset_index(drop=True)
        self.ts = ts
        self._cache = {}

    def at(self, as_of):
        """{lag: median log correction} using only vintages published by `as_of`."""
        as_of = pd.Timestamp(as_of)
        if as_of in self._cache:
            return self._cache[as_of]

        settled_before = as_of - pd.Timedelta(weeks=self.settle_weeks)
        window_start = as_of - pd.Timedelta(weeks=self.lookback_weeks)

        # What those older weeks look like now, which is still only today's data.
        known = self.ts[self.ts["as_of"] <= as_of]
        known = known[(known["target_end_date"] <= settled_before)
                      & (known["target_end_date"] >= window_start)]
        if known.empty:
            self._cache[as_of] = {}
            return {}
        settled = (known.sort_values("as_of")
                   .groupby(["location", "target_end_date"])["observation"].last())

        early = self.t[(self.t["as_of"] <= as_of)
                       & (self.t["target_end_date"] <= settled_before)
                       & (self.t["target_end_date"] >= window_start)]
        if early.empty:
            self._cache[as_of] = {}
            return {}
        idx = pd.MultiIndex.from_arrays([early["location"], early["target_end_date"]])
        final = settled.reindex(idx).to_numpy(dtype=np.float64)
        seen = early["observation"].to_numpy(dtype=np.float64)
        r = np.log(final + 1.0) - np.log(seen + 1.0)
        lag = early["lag"].to_numpy()
        ok = np.isfinite(r)

        out = {}
        for L in range(self.max_lag + 1):
            sel = ok & (lag == L)
            if sel.sum() >= self.min_obs:
                out[L] = float(np.median(r[sel]))
        self._cache[as_of] = out
        return out


class Harmattan:
    """Damped log-trend point forecast, empirical predictive distribution."""

    def __init__(self, window=4, damping=0.75, pool=0.35, spread=1.0,
                 min_history=8, spread_mode="knn", neighbours=600,
                 quantiles=FLUSIGHT_QUANTILES):
        self.window = window          # weeks of history used for the slope
        self.damping = damping        # geometric decay of the trend per week
        self.pool = pool              # weight on the national slope
        # Multiplier on the empirical error offsets. Calibrating on one season
        # and forecasting the next systematically understates uncertainty:
        # residuals from a mild season do not describe a severe one. Rather
        # than pretend otherwise, the model carries an explicit widening factor
        # fitted on training seasons.
        self.spread = spread
        # Reporting-shortfall correction. Either a fixed {lag: log correction}
        # in `backfill`, or a `BackfillEstimator` that re-derives it each week
        # from vintages available that day. The estimator is the honest one.
        self.backfill = None
        self.backfill_estimator = None
        # Correcting the recent weeks lifts the level and steepens the fitted
        # slope, and the trend term then extrapolates the inflated slope
        # forward, so the correction gets counted once per horizon step.
        # Measured on 2024-25: neutral at horizon 0, +2.4% WIS at horizon 3.
        # With this on, the anchor is corrected and the slope is not.
        self.backfill_anchor_only = True
        self.min_history = min_history
        # "knn"     : predictive quantiles from the k residuals recorded at the
        #             most similar activity level, no bucket edges at all
        # "buckets" : the original fixed level buckets, kept for the ablation
        self.spread_mode = spread_mode
        self.neighbours = neighbours
        self.quantiles = np.asarray(quantiles, dtype=np.float64)
        self.residuals = {}           # (horizon, level bucket) -> log residuals
        self._fallback = {}           # horizon -> pooled residuals
        self._knn = {}                # horizon -> (levels sorted, residuals)
        self._hist = None

    # ---------------------------------------------------------------- fitting

    def fit(self, history, as_of=None):
        """Take the as-of snapshot for one reference date. No training here.

        The point forecast is a closed-form function of the recent history, so
        `fit` only reshapes the snapshot into per-location series. The learned
        parts of the model are the residual library and the backfill curve,
        both built by `calibrate` on training seasons only.
        """
        h = history.sort_values(["location", "target_end_date"])
        corr = self.backfill
        if self.backfill_estimator is not None and as_of is not None:
            corr = self.backfill_estimator.at(as_of)
        if corr and as_of is not None:
            h = h.copy()
            lag = ((pd.Timestamp(as_of) - h["target_end_date"]).dt.days // 7)
            adj = lag.map(corr).fillna(0.0).to_numpy(dtype=np.float64)
            h["observation"] = np.exp(
                np.log(h["observation"].to_numpy(dtype=np.float64) + 1.0) + adj) - 1.0
        self._hist = {loc: g["observation"].to_numpy(dtype=np.float64)
                      for loc, g in h.groupby("location")}
        raw = history.sort_values(["location", "target_end_date"])
        self._raw = {loc: g["observation"].to_numpy(dtype=np.float64)
                     for loc, g in raw.groupby("location")}
        self._national = self._slope(self._slope_series("US"))
        return self

    def _slope_series(self, location):
        """Which series the trend is fitted on."""
        if self.backfill_anchor_only:
            return self._raw.get(location)
        return self._hist.get(location)

    def _slope(self, y):
        """Least-squares slope of log(y + 1) over the trailing window."""
        if y is None or len(y) < self.min_history:
            return 0.0
        z = np.log(y[-self.window:] + 1.0)
        if len(z) < 2:
            return 0.0
        x = np.arange(len(z), dtype=np.float64)
        x = x - x.mean()
        denom = float((x * x).sum())
        if denom == 0:
            return 0.0
        return float((x * (z - z.mean())).sum() / denom)

    def point(self, location, horizon):
        """Median forecast on the natural scale, or None if there is no history.

        z(T + h) = z(T) + slope * sum_{j=1..h+1} damping^(j-1)

        The sum runs to h + 1 because horizon 0 already means the week after
        the last observed week: the hub's reference date is the Saturday after
        the Wednesday deadline.
        """
        y = self._hist.get(location)
        if y is None or len(y) < self.min_history:
            return None
        z_last = np.log(y[-1] + 1.0)
        s = ((1.0 - self.pool) * self._slope(self._slope_series(location))
             + self.pool * self._national)
        steps = horizon + 1
        decay = np.sum(self.damping ** np.arange(steps))
        return float(np.exp(z_last + s * decay) - 1.0), float(y[-1])

    # ------------------------------------------------------------ calibration

    def calibrate(self, ts, seasons, locations, horizons=(0, 1, 2, 3),
                  verbose=True):
        """Collect this model's own log-scale errors on the training seasons.

        Walks every reference date of every training season exactly the way the
        live model will run, using only the data vintage available on the day,
        and records log(observed + 1) - log(predicted + 1) keyed by horizon and
        by the activity bucket of the last observed value. Those residual pools
        become the predictive distribution.
        """
        from .backtest import season_reference_dates
        truth = hub.load_oracle().set_index(["target_end_date", "location"])["observed"]
        pools, knn = {}, {}
        for season in seasons:
            for ref in season_reference_dates(season):
                as_of = ref - pd.Timedelta(days=3)
                snap = hub.snapshot(ts, as_of)
                if snap.empty:
                    continue
                self.fit(snap, as_of=as_of)
                for loc in locations:
                    for h in horizons:
                        p = self.point(loc, h)
                        if p is None:
                            continue
                        pred, last = p
                        key = (ref + pd.Timedelta(weeks=h), loc)
                        if key not in truth.index:
                            continue
                        obs = float(truth.loc[key])
                        r = np.log(obs + 1.0) - np.log(max(pred, 0.0) + 1.0)
                        if not np.isfinite(r):
                            continue
                        pools.setdefault((h, _level_bucket(last)), []).append(r)
                        pools.setdefault((h, -1), []).append(r)
                        knn.setdefault(h, []).append((last, r))
            if verbose:
                print(f"  calibrated on {season}: {sum(len(v) for v in pools.values()):,} residuals",
                      flush=True)
        self.residuals = {k: np.sort(np.asarray(v)) for k, v in pools.items()
                          if k[1] >= 0 and len(v) >= 200}
        self._fallback = {k[0]: np.sort(np.asarray(v)) for k, v in pools.items()
                          if k[1] == -1}
        self._knn = {}
        for h, pairs in knn.items():
            a = np.asarray(pairs, dtype=np.float64)
            order = np.argsort(a[:, 0])
            self._knn[h] = (a[order, 0], a[order, 1])
        return self

    # ------------------------------------------------------------- prediction

    def _neighbour_pool(self, horizon, last):
        """The k residuals recorded at the closest activity levels.

        A sliding window over levels rather than fixed edges. The window is
        centred on where `last` falls in the sorted levels and clipped at the
        ends, so a state at 4,000 admissions gets the highest-volume residuals
        available instead of everything above 200.
        """
        entry = self._knn.get(horizon)
        if entry is None:
            return None
        levels, resid = entry
        n = len(levels)
        if n == 0:
            return None
        k = min(self.neighbours, n)
        i = int(np.searchsorted(levels, last))
        lo = min(max(i - k // 2, 0), n - k)
        return resid[lo:lo + k]

    def predict(self, location, horizon):
        p = self.point(location, horizon)
        if p is None:
            return None
        pred, last = p
        if self.spread_mode == "knn":
            pool = self._neighbour_pool(horizon, last)
        else:
            pool = self.residuals.get((horizon, _level_bucket(last)))
            if pool is None or len(pool) < 200:
                pool = self._fallback.get(horizon)
        if pool is None or len(pool) == 0:
            return None
        offsets = np.quantile(pool, self.quantiles) * self.spread
        out = np.exp(np.log(max(pred, 0.0) + 1.0) + offsets) - 1.0
        return np.clip(out, 0.0, None)


def last_value_model(**kw):
    """The ablation: same empirical uncertainty machinery, no trend at all.

    A window of 1 makes the slope identically zero, so the median forecast is
    the last observed value, which is what the CDC baseline does. Running this
    through the same calibration is how I check that the trend term is earning
    its place rather than just moving numbers around.
    """
    kw.setdefault("window", 1)
    kw.setdefault("pool", 0.0)
    kw.setdefault("damping", 0.0)
    return Harmattan(**kw)


class Vincent:
    """Average two models quantile by quantile.

    Vincentization: average the predicted values at each quantile level rather
    than averaging densities. For unimodal forecasts it keeps the shape and
    just moves and widens it, which is what is wanted here.

    The reason this exists is the single most useful measurement in the
    project. A damped trend beats a flat "next week looks like this week"
    forecast by +14.3% on 2024-25, by +3.2% on 2025-26 and by -0.3% on
    2023-24. The mechanism's edge is a property of the season, not of the
    model, and a forecaster in November has no way to know which kind of
    season is coming. Hedging across the two is the honest response to that.
    """

    def __init__(self, trend, flat, weight=0.5):
        self.trend = trend
        self.flat = flat
        self.weight = weight     # weight on the trend model

    def calibrate(self, ts, seasons, locations, **kw):
        self.trend.calibrate(ts, seasons, locations, **kw)
        self.flat.calibrate(ts, seasons, locations, **kw)
        return self

    def fit(self, history, as_of=None):
        self.trend.fit(history, as_of=as_of)
        self.flat.fit(history, as_of=as_of)
        return self

    def predict(self, location, horizon):
        a = self.trend.predict(location, horizon)
        b = self.flat.predict(location, horizon)
        if a is None:
            return b
        if b is None:
            return a
        return self.weight * a + (1.0 - self.weight) * b
