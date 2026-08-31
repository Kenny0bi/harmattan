"""Proper scoring for quantile forecasts, built from the definitions.

The FluSight hub ranks models by weighted interval score. Everything in this
file is written from the papers rather than pulled from a library, because the
whole point of the retrospective backtest is that I can defend the number I
publish, and the fastest way to lie to yourself is to trust somebody else's
scorer without checking it.

Reference: Bracher, Ray, Gneiting, Reich (2021), "Evaluating epidemic forecasts
in an interval format", PLoS Comput Biol. https://arxiv.org/abs/2005.12881
"""

import numpy as np

# The 23 quantile levels FluSight requires for `wk inc flu hosp`.
FLUSIGHT_QUANTILES = np.array([
    0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
    0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99,
])


def pinball_loss(y, q, tau):
    """Quantile (pinball) loss, the elementary building block.

    L_tau(y, q) = (y - q) * tau            if y >= q
                  (q - y) * (1 - tau)      otherwise

    Broadcasts over any shape. `y` is the observation, `q` the predicted
    quantile at level `tau`.
    """
    y = np.asarray(y, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    diff = y - q
    return np.where(diff >= 0, tau * diff, (tau - 1.0) * diff)


def interval_score(y, lower, upper, alpha):
    """The (1 - alpha) central interval score.

    IS_alpha = (u - l) + (2/alpha)(l - y) 1{y < l} + (2/alpha)(y - u) 1{y > u}

    Sharpness plus a penalty for each side you miss, with the penalty scaled so
    that narrow intervals are only worth it if you are actually right.
    """
    y = np.asarray(y, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    width = upper - lower
    under = (2.0 / alpha) * np.clip(lower - y, 0.0, None)
    over = (2.0 / alpha) * np.clip(y - upper, 0.0, None)
    return width + under + over


def wis(y, quantiles, levels=FLUSIGHT_QUANTILES):
    """Weighted interval score, computed as the mean pinball loss times two.

    `quantiles` is (..., K) predicted values aligned with `levels` (length K),
    `y` is (...,). Returns (...).

    Two equivalent definitions exist and `tests/test_scoring.py` checks they
    agree: the interval decomposition in Bracher et al. equation 3, and the
    average pinball loss across all K levels scaled by 2. The second form is
    what runs here because it is one vectorised expression with no special
    casing for the median.
    """
    levels = np.asarray(levels, dtype=np.float64)
    quantiles = np.asarray(quantiles, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)[..., None]
    return 2.0 * pinball_loss(y, quantiles, levels).mean(axis=-1)


def wis_by_intervals(y, quantiles, levels=FLUSIGHT_QUANTILES):
    """The same score written the way the paper defines it, for the test.

    Requires `levels` to be symmetric around a median, which the FluSight set is.
    """
    levels = np.asarray(levels, dtype=np.float64)
    quantiles = np.asarray(quantiles, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    med_idx = int(np.argmin(np.abs(levels - 0.5)))
    if not np.isclose(levels[med_idx], 0.5):
        raise ValueError("interval form needs a median among the levels")

    lows = np.where(levels < 0.5)[0]
    total = 0.5 * np.abs(y - quantiles[..., med_idx])
    k = 0
    for li in lows:
        alpha = 2.0 * levels[li]
        ui = int(np.argmin(np.abs(levels - (1.0 - levels[li]))))
        if not np.isclose(levels[ui], 1.0 - levels[li]):
            raise ValueError(f"no upper partner for level {levels[li]}")
        total = total + (alpha / 2.0) * interval_score(
            y, quantiles[..., li], quantiles[..., ui], alpha)
        k += 1
    return total / (k + 0.5)


def wis_components(y, quantiles, levels=FLUSIGHT_QUANTILES):
    """Split WIS into sharpness, overprediction and underprediction.

    Every interval contributes its width (what you paid for being vague) plus,
    if the truth fell outside, a penalty on one side only. Summing those three
    parts separately says *why* a model scored what it did: a wide, safe model
    and a narrow, wrong model can land on the same total for opposite reasons,
    and only the decomposition tells them apart.

    Naming, because I got this backwards first time round and it inverted a
    conclusion. Following Bracher et al.:

      overprediction   the truth came in BELOW the interval, so the forecast
                       was too high
      underprediction  the truth came in ABOVE the interval, so the forecast
                       was too low

    The three parts add back to `wis` exactly, which is asserted in the tests.
    Returns (sharpness, overprediction, underprediction).
    """
    levels = np.asarray(levels, dtype=np.float64)
    q = np.asarray(quantiles, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    med_idx = int(np.argmin(np.abs(levels - 0.5)))
    lows = np.where(levels < 0.5)[0]

    # The median enters as half an interval of zero width: pure penalty, and
    # it belongs to whichever side the truth fell on.
    med = q[..., med_idx]
    sharp = np.zeros_like(y, dtype=np.float64)
    over = 0.5 * np.clip(med - y, 0.0, None)    # forecast above the truth
    under = 0.5 * np.clip(y - med, 0.0, None)   # forecast below the truth

    k = 0
    for li in lows:
        alpha = 2.0 * levels[li]
        ui = int(np.argmin(np.abs(levels - (1.0 - levels[li]))))
        lo, hi = q[..., li], q[..., ui]
        w = alpha / 2.0
        sharp = sharp + w * (hi - lo)
        over = over + w * (2.0 / alpha) * np.clip(lo - y, 0.0, None)
        under = under + w * (2.0 / alpha) * np.clip(y - hi, 0.0, None)
        k += 1

    d = k + 0.5
    return sharp / d, over / d, under / d


def absolute_error(y, quantiles, levels=FLUSIGHT_QUANTILES):
    """MAE against the predictive median, the hub's point-forecast column."""
    levels = np.asarray(levels, dtype=np.float64)
    med_idx = int(np.argmin(np.abs(levels - 0.5)))
    return np.abs(np.asarray(y, dtype=np.float64)
                  - np.asarray(quantiles, dtype=np.float64)[..., med_idx])


def interval_coverage(y, quantiles, nominal, levels=FLUSIGHT_QUANTILES):
    """Did the central `nominal` interval contain the truth? Boolean per row.

    Calibration is the half of forecasting that a single accuracy number hides:
    a model can win on WIS while being systematically overconfident.
    """
    levels = np.asarray(levels, dtype=np.float64)
    lo_level = (1.0 - nominal) / 2.0
    hi_level = 1.0 - lo_level
    li = int(np.argmin(np.abs(levels - lo_level)))
    ui = int(np.argmin(np.abs(levels - hi_level)))
    if not (np.isclose(levels[li], lo_level) and np.isclose(levels[ui], hi_level)):
        raise ValueError(f"levels do not contain the {nominal} interval")
    q = np.asarray(quantiles, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return (y >= q[..., li]) & (y <= q[..., ui])


def relative_wis(model_scores, reference_scores):
    """Plain relative WIS: mean model score over mean reference score.

    This is the column most people quote, and it is only fair when both models
    forecast the same set of tasks, which is why callers must align first.
    """
    m = np.asarray(model_scores, dtype=np.float64)
    r = np.asarray(reference_scores, dtype=np.float64)
    if m.shape != r.shape:
        raise ValueError("scores must be aligned before taking a ratio")
    denom = r.mean()
    if denom == 0:
        return np.nan
    return float(m.mean() / denom)


def pairwise_log_relative_wis(scores_by_model, min_overlap=1):
    """The hub's headline ranking statistic, done the way the hub does it.

    For every ordered pair of models, restrict to the forecast tasks they both
    submitted, take the ratio of their mean WIS on that common set, then take
    the geometric mean of a model's ratios against all opponents. Working in
    logs makes the geometric mean a plain average and keeps the comparison
    symmetric: theta(A,B) = -theta(B,A).

    This matters because models did not all forecast the same weeks or states.
    Ranking on raw mean WIS would reward a model that only showed up for easy
    weeks. That is exactly what the raw column does, and the 2025-26 table
    shows it: two models with two forecasts each sit at the top on absolute WIS.

    `scores_by_model` maps model name -> dict of task key -> WIS.
    Returns model name -> mean log ratio (lower is better).
    """
    models = sorted(scores_by_model)
    out = {}
    for a in models:
        sa = scores_by_model[a]
        logs = []
        for b in models:
            if a == b:
                continue
            sb = scores_by_model[b]
            common = sa.keys() & sb.keys()
            if len(common) < min_overlap:
                continue
            common = list(common)
            ma = np.mean([sa[k] for k in common])
            mb = np.mean([sb[k] for k in common])
            if ma <= 0 or mb <= 0:
                continue
            logs.append(np.log(ma / mb))
        out[a] = float(np.mean(logs)) if logs else np.nan
    return out


def pairwise_relative_wis(scores_by_model, reference, min_overlap=1):
    """Pairwise relative WIS on the hub's scale, where the baseline is 1.0.

    Exponentiate the mean log ratio to get a geometric mean, then divide by the
    reference model's value so the number reads as "fraction of the baseline's
    error". Below 1 beats the baseline.
    """
    logs = pairwise_log_relative_wis(scores_by_model, min_overlap=min_overlap)
    if reference not in logs or not np.isfinite(logs[reference]):
        raise ValueError(f"reference model {reference!r} has no pairwise score")
    ref = np.exp(logs[reference])
    return {m: float(np.exp(v) / ref) for m, v in logs.items()}
