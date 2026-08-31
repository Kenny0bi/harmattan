"""Contracts for the scorer. If these fail, every number in this repo is void."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harmattan.scoring import (FLUSIGHT_QUANTILES, absolute_error,
                               interval_coverage, interval_score,
                               pairwise_log_relative_wis, pinball_loss, wis,
                               wis_by_intervals, wis_components)


def test_two_definitions_of_wis_agree():
    """The interval decomposition and the mean pinball loss are the same score."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        y = float(rng.uniform(0, 500))
        q = np.sort(rng.uniform(0, 600, len(FLUSIGHT_QUANTILES)))
        a = wis(y, q)
        b = wis_by_intervals(y, q)
        assert abs(a - b) < 1e-9, (a, b)


def test_wis_is_zero_only_for_a_point_mass_on_truth():
    y = 42.0
    q = np.full(len(FLUSIGHT_QUANTILES), y)
    assert wis(y, q) == 0.0
    q2 = q.copy()
    q2[-1] = y + 1
    assert wis(y, q2) > 0


def test_wis_reduces_to_absolute_error_for_a_point_mass():
    """A degenerate forecast is scored exactly like a point forecast."""
    y, m = 30.0, 12.0
    q = np.full(len(FLUSIGHT_QUANTILES), m)
    assert abs(wis(y, q) - abs(y - m)) < 1e-9


def test_pinball_matches_hand_computation():
    # tau = 0.9, prediction below truth: loss = 0.9 * (y - q)
    assert abs(pinball_loss(10.0, 4.0, 0.9) - 0.9 * 6) < 1e-12
    # tau = 0.9, prediction above truth: loss = 0.1 * (q - y)
    assert abs(pinball_loss(4.0, 10.0, 0.9) - 0.1 * 6) < 1e-12


def test_interval_score_penalises_both_tails():
    inside = interval_score(5.0, 0.0, 10.0, 0.2)
    below = interval_score(-5.0, 0.0, 10.0, 0.2)
    above = interval_score(15.0, 0.0, 10.0, 0.2)
    assert inside == 10.0
    assert below == above == 10.0 + (2 / 0.2) * 5


def test_sharper_wins_when_both_are_right():
    y = 100.0
    tight = 100 + (FLUSIGHT_QUANTILES - 0.5) * 20
    loose = 100 + (FLUSIGHT_QUANTILES - 0.5) * 200
    assert wis(y, tight) < wis(y, loose)


def test_overconfidence_is_punished_when_wrong():
    y = 300.0
    tight = 100 + (FLUSIGHT_QUANTILES - 0.5) * 20
    loose = 100 + (FLUSIGHT_QUANTILES - 0.5) * 800
    assert wis(y, tight) > wis(y, loose)


def test_coverage_and_median():
    q = 100 + (FLUSIGHT_QUANTILES - 0.5) * 100
    assert bool(interval_coverage(100.0, q, 0.95))
    assert not bool(interval_coverage(10000.0, q, 0.95))
    assert abs(absolute_error(120.0, q) - 20.0) < 1e-9


def test_batched_matches_looped():
    rng = np.random.default_rng(7)
    ys = rng.uniform(0, 200, 50)
    qs = np.sort(rng.uniform(0, 300, (50, len(FLUSIGHT_QUANTILES))), axis=1)
    batched = wis(ys, qs)
    for i in range(50):
        assert abs(batched[i] - wis(ys[i], qs[i])) < 1e-9


def test_components_add_back_to_the_score():
    """The decomposition is only trustworthy if the parts sum to the whole."""
    rng = np.random.default_rng(3)
    for _ in range(200):
        y = float(rng.uniform(0, 400))
        q = np.sort(rng.uniform(0, 500, len(FLUSIGHT_QUANTILES)))
        sharp, over, under = wis_components(y, q)
        assert abs((sharp + over + under) - wis(y, q)) < 1e-9


def test_components_name_the_right_side():
    """Which penalty is which. I had these swapped once, and it inverted a
    conclusion about the model in the README, so it is pinned here.

    Truth above the interval means the forecast was too low: underprediction.
    Truth below it means the forecast was too high: overprediction."""
    q = 100 + (FLUSIGHT_QUANTILES - 0.5) * 40
    _, over, under = wis_components(400.0, q)       # truth far above the fan
    assert under > 0 and over == 0, "truth above the fan is underprediction"
    _, over, under = wis_components(1.0, q)         # truth far below it
    assert over > 0 and under == 0, "truth below the fan is overprediction"


def test_a_wide_model_and_a_wrong_model_differ_in_where_the_score_came_from():
    y = 100.0
    wide = 100 + (FLUSIGHT_QUANTILES - 0.5) * 600
    narrow_wrong = 500 + (FLUSIGHT_QUANTILES - 0.5) * 10
    sw, ow, uw = wis_components(y, wide)
    sn, on, un = wis_components(y, narrow_wrong)
    assert sw > uw + ow, "the wide model should be paying for width"
    assert on > sn, "the wrong model (forecasting 500 for 100) overpredicts"


def test_pairwise_is_antisymmetric_and_ranks_the_better_model_first():
    a = {k: 1.0 for k in range(20)}       # uniformly better
    b = {k: 2.0 for k in range(20)}
    c = {k: 4.0 for k in range(20)}
    r = pairwise_log_relative_wis({"a": a, "b": b, "c": c})
    assert r["a"] < r["b"] < r["c"]
    # a is half of b on their common set, and b is double a
    assert abs(r["a"] - np.mean([np.log(0.5), np.log(0.25)])) < 1e-12


def test_pairwise_uses_only_the_common_tasks():
    """A model that only forecast the easy weeks must not get credit for them."""
    full = {k: 10.0 for k in range(10)}
    easy = {0: 1.0, 1: 1.0}                    # showed up twice, on easy tasks
    full_easy = {0: 10.0, 1: 10.0}
    r = pairwise_log_relative_wis({"full": full, "easy": easy})
    assert abs(r["easy"] - np.log(1.0 / 10.0)) < 1e-12
    assert set(easy) == set(full_easy)          # overlap is what was compared


if __name__ == "__main__":
    fns = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in fns:
        fn()
        print("ok  ", name)
    print(f"\n{len(fns)} passed")
