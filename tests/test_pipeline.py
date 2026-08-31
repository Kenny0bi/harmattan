"""Contracts for the data layer and the backtest.

These are the tests that would have caught the bug that cost me an evening: a
handful of jurisdictions do not report in a given week, the hub carries those
cells as missing, and a single missing value inside a residual pool makes every
quantile of that pool NaN. The model still returned numbers. They were just
silently useless, and the only visible symptom was 50% intervals covering 27%
of observations.

So: no NaN survives into anything the model reads, and no backtest can see a
week that had not happened yet.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harmattan import backtest, hub
from harmattan.models import Harmattan, _level_bucket, last_value_model
from harmattan.scoring import FLUSIGHT_QUANTILES

_TS = None
_TRUTH = None


def data():
    global _TS, _TRUTH
    if _TS is None:
        _TS = hub.load_time_series()
        _TRUTH = hub.load_oracle()
    return _TS, _TRUTH


def test_truth_and_history_carry_no_missing_values():
    ts, truth = data()
    assert truth["observed"].notna().all()
    assert ts["observation"].notna().all()
    assert np.isfinite(truth["observed"]).all()


def test_truth_has_one_value_per_week_and_place():
    _, truth = data()
    assert not truth.duplicated(["target_end_date", "location"]).any()


def test_snapshot_cannot_see_the_future():
    ts, _ = data()
    for as_of in ("2024-01-10", "2025-02-05", "2026-01-07"):
        snap = hub.snapshot(ts, as_of)
        assert not snap.empty
        assert snap["target_end_date"].max() <= pd.Timestamp(as_of)


def test_snapshot_is_the_vintage_not_a_rebuild():
    """Each as_of in the hub carries the whole history, which is what lets
    `snapshot` take one vintage instead of reducing row by row. If that ever
    stops being true this test fails and the fast path has to go."""
    ts, _ = data()
    for as_of in sorted(ts["as_of"].unique())[-5:]:
        vintage = ts[ts["as_of"] == as_of]
        assert vintage["target_end_date"].nunique() > 50
        assert vintage["location"].nunique() >= 50


def test_snapshot_has_one_row_per_week_and_place():
    """Two vintages ship duplicate rows, one of them with conflicting values.
    A repeated week inside a location's series silently corrupts the trend."""
    ts, _ = data()
    for as_of in ("2026-02-04", "2026-05-27", "2025-01-08", "2024-02-07"):
        snap = hub.snapshot(ts, as_of)
        assert not snap.duplicated(["location", "target_end_date"]).any(), as_of


def test_snapshots_actually_differ_because_the_data_gets_revised():
    ts, _ = data()
    early = hub.snapshot(ts, "2026-02-04").set_index(["location", "target_end_date"])
    late = hub.snapshot(ts, "2026-07-08").set_index(["location", "target_end_date"])
    common = early.index.intersection(late.index)
    assert len(common) > 1000
    changed = (early.loc[common, "observation"].to_numpy()
               != late.loc[common, "observation"].to_numpy())
    assert changed.any(), "no revisions found; the vintage logic is doing nothing"


def test_level_buckets_are_ordered_and_total():
    assert _level_bucket(0) == 0
    assert _level_bucket(4) == 0
    assert _level_bucket(5) == 1
    assert _level_bucket(19) == 1
    assert _level_bucket(1000) == 4
    assert _level_bucket(1e9) == 4


def test_calibration_produces_clean_pools():
    ts, truth = data()
    locs = sorted(x for x in truth["location"].unique() if x != "US")
    m = Harmattan().calibrate(ts, ["2023-24"], locs, verbose=False)
    assert m.residuals, "no residual pools were built"
    for key, pool in m.residuals.items():
        assert np.isfinite(pool).all(), f"NaN or inf in pool {key}"
        assert len(pool) >= 200
        assert (np.diff(pool) >= 0).all(), "pools must be sorted"
    for key, pool in m._fallback.items():
        assert np.isfinite(pool).all()


def test_predictions_are_finite_monotone_and_non_negative():
    ts, truth = data()
    locs = sorted(x for x in truth["location"].unique() if x != "US")
    m = Harmattan().calibrate(ts, ["2023-24"], locs, verbose=False)
    m.fit(hub.snapshot(ts, "2025-01-08"))
    checked = 0
    for loc in locs:
        for h in (0, 1, 2, 3):
            q = m.predict(loc, h)
            if q is None:
                continue
            assert np.isfinite(q).all(), f"non-finite quantiles at {loc} h{h}"
            assert (q >= 0).all(), f"negative admissions at {loc} h{h}"
            assert (np.diff(q) >= -1e-9).all(), f"crossing quantiles at {loc} h{h}"
            assert len(q) == len(FLUSIGHT_QUANTILES)
            checked += 1
    assert checked > 150, f"only {checked} predictions produced"


def test_calibrated_intervals_are_honest_in_sample():
    """The empirical predictive distribution has to hit its nominal coverage on
    the data it was calibrated on. This is the check that failed at 26% while
    the pools were NaN-contaminated."""
    ts, truth = data()
    locs = sorted(x for x in truth["location"].unique() if x != "US")
    m = Harmattan().calibrate(ts, ["2023-24"], locs, verbose=False)
    s = backtest.run(m, "2023-24", ts=ts, truth=truth, locations=locs, progress=False)
    assert abs(s["cov50"].mean() - 0.50) < 0.06, s["cov50"].mean()
    assert abs(s["cov95"].mean() - 0.95) < 0.06, s["cov95"].mean()


def test_the_trend_term_earns_its_place():
    """The damped trend must beat the same machinery with the trend switched
    off. If it does not, the extra parameters are decoration."""
    ts, truth = data()
    locs = sorted(x for x in truth["location"].unique() if x != "US")
    trend = Harmattan().calibrate(ts, ["2023-24"], locs, verbose=False)
    flat = last_value_model().calibrate(ts, ["2023-24"], locs, verbose=False)
    a = backtest.run(trend, "2024-25", ts=ts, truth=truth, locations=locs, progress=False)
    b = backtest.run(flat, "2024-25", ts=ts, truth=truth, locations=locs, progress=False)
    assert a["wis"].mean() < b["wis"].mean(), (a["wis"].mean(), b["wis"].mean())


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in fns:
        fn()
        print("ok  ", name, flush=True)
    print(f"\n{len(fns)} passed")
