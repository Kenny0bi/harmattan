"""Contracts for the file that actually gets pushed to the CDC.

A malformed submission is rejected by the hub's automated validation and the
week is simply lost, so every failure mode worth having is a test here rather
than a surprise on a Wednesday night.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harmattan.scoring import FLUSIGHT_QUANTILES
from harmattan.submit import build, next_reference_date, validate, write

LOCS = ["US", "01", "06", "36"]


class FakeModel:
    """Predictable, valid forecasts. Handy because the real model needs 2 GB."""

    def __init__(self, level=100.0, broken=None):
        self.level = level
        self.broken = broken

    def predict(self, location, horizon):
        if self.broken == "missing" and location == "06":
            return None
        q = self.level * (1 + (FLUSIGHT_QUANTILES - 0.5))
        if self.broken == "negative":
            q = q - self.level
            q[0] = -1.0
        if self.broken == "crossing":
            q = q.copy()
            q[10], q[11] = q[11], q[10]
        return q


def test_reference_date_is_the_saturday_of_the_deadline_week():
    # Wednesday 2026-11-18 -> Saturday 2026-11-21
    assert next_reference_date("2026-11-18") == pd.Timestamp("2026-11-21")
    # a Saturday maps to itself
    assert next_reference_date("2026-11-21") == pd.Timestamp("2026-11-21")
    # Monday looks ahead to the same week's Saturday
    assert next_reference_date("2026-11-16") == pd.Timestamp("2026-11-21")
    for d in pd.date_range("2026-10-01", "2027-01-31"):
        assert next_reference_date(d).dayofweek == 5


def test_a_clean_submission_has_the_exact_shape_the_hub_wants():
    df = build(FakeModel(), "2026-11-21", LOCS)
    validate(df, LOCS)
    assert len(df) == len(LOCS) * 4 * len(FLUSIGHT_QUANTILES)
    assert set(df["horizon"]) == {0, 1, 2, 3}
    assert set(df["target_end_date"]) == {
        "2026-11-21", "2026-11-28", "2026-12-05", "2026-12-12"}


def test_validation_rejects_a_non_saturday_reference_date():
    df = build(FakeModel(), "2026-11-20", LOCS)   # a Friday
    try:
        validate(df, LOCS)
    except ValueError as e:
        assert "Saturday" in str(e)
    else:
        raise AssertionError("a Friday reference date was accepted")


def test_validation_rejects_negative_and_crossing_quantiles():
    for broken, needle in (("negative", "negative"), ("crossing", "cross")):
        df = build(FakeModel(broken=broken), "2026-11-21", LOCS)
        try:
            validate(df, LOCS)
        except ValueError as e:
            assert needle in str(e).lower(), str(e)
        else:
            raise AssertionError(f"{broken} submission was accepted")


def test_validation_rejects_a_missing_location():
    df = build(FakeModel(broken="missing"), "2026-11-21", LOCS)
    try:
        validate(df, LOCS)
    except ValueError as e:
        assert "missing locations" in str(e)
    else:
        raise AssertionError("a submission with a missing state was accepted")


def test_validation_rejects_a_dropped_quantile_level():
    df = build(FakeModel(), "2026-11-21", LOCS)
    df = df[~((df["location"] == "01") & (df["horizon"] == 2)
              & (df["output_type_id"] == 0.5))]
    try:
        validate(df, LOCS)
    except ValueError as e:
        assert "quantile levels" in str(e)
    else:
        raise AssertionError("a submission missing the median was accepted")


def test_written_file_is_named_the_way_the_hub_expects():
    df = build(FakeModel(), "2026-11-21", LOCS)
    with tempfile.TemporaryDirectory() as d:
        p = write(validate(df, LOCS), d)
        assert p.name == "2026-11-21-harmattan-harmattan.csv"
        assert p.parent.name == "harmattan-harmattan"
        back = pd.read_csv(p, dtype={"location": str})
        assert len(back) == len(df)


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in fns:
        fn()
        print("ok  ", name)
    print(f"\n{len(fns)} passed")
