# harmattan

I built a probabilistic influenza forecaster and an independent scorer for the
CDC's FluSight hub, then reproduced the CDC's own published season evaluation
from the raw submission files to prove the scorer was right, and only then let
my model near the season it had never seen.

The scorer reproduces the CDC's numbers exactly. The model beats their baseline
and finishes mid-field. Both of those are in here, along with the methodology
mistake that cost me most of a night and the measurement that explains it.

![Where I landed](assets/field.svg)

The harmattan is the dry-season wind off the Sahara. It carries dust, the sky
goes the colour of weak tea, and the respiratory season climbs behind it.

## What this is

Every winter the CDC runs [FluSight](https://github.com/cdcepi/FluSight-forecast-hub),
an open forecasting challenge. Teams from CMU, Columbia, Johns Hopkins, Cornell,
Los Alamos, Google and about fifty other groups submit weekly probabilistic
forecasts of influenza hospital admissions for 53 US jurisdictions, and everyone
is scored in public by weighted interval score. Anyone can enter by pull request.

The 2025-26 season is finished and the hub holds every team's forecasts plus the
ground truth, so this repository does three things:

1. **Scores the whole season from scratch.** 284,197 forecasts from 59 models in
   about 50 seconds, with WIS, MAE, coverage and the score decomposition written
   from the papers rather than pulled from a library.
2. **Reproduces the CDC's published evaluation** to show the scorer is correct.
3. **Enters my own model into that field** under a protocol designed to stop me
   fooling myself, and reports where it actually landed.

The submission pipeline for the live 2026-27 season is built and tested. First
reference date is around 21 November 2026.

## The reproduction, which is the part that makes the rest mean anything

The CDC Flu Modeling Unit published a season evaluation on 27 May 2026 covering
58 models. I rebuilt that table from the raw parquet and CSV submissions:

| Column | Agreement with the CDC's published table |
|---|---|
| Absolute WIS | **58 of 58 models within 0.005** |
| MAE | 58 of 58 within 0.005 |
| 95% interval coverage | 58 of 58 within 0.005 |
| Their ranking column | not recovered, Spearman 0.90 |

Three things had to be right at once, and each one cost me a version:

- **Scope.** Horizons 0 to 3 (the hindcast horizon is not scored), the 52
  jurisdictions without the US national aggregate, and reference dates through
  2026-05-23. A complete submitter has 5,616 forecasts, which is what their
  count column says.
- **Vintage.** You cannot reproduce someone's number without scoring against
  the numbers they had. Scored against the fully revised data, every value
  shifts. Scored against the data as it stood on 27 May, they match.
- **Ranking.** The CDC sorts by a column called "Log Relative WIS" and does not
  publish the formula. I grid-searched about forty plausible definitions
  (ratio-of-means against pairwise log-scale, per-forecast against
  per-location-week units, four offset constants, four minimum-overlap
  thresholds). Pairwise on the log scale is clearly the right family, and my
  best reconstruction correlates at Spearman 0.90 with their ordering, not 1.0.
  I could not close that gap, so it is written up as a limitation rather than
  quietly smoothed over.

## What the surveillance data actually looks like

![The number moves after you have been graded on it](assets/revision.svg)

NHSN reports are incomplete when first published. Across the 2025-26 season,
78% of week-jurisdiction cells were revised after first publication and 74% of
those revisions were upward. At the moment a forecaster reads it, the week that
just ended stands at a median of **91.6%** of its eventual count, and in the
worst tenth of cases below 73%. Alabama's week ending 14 February 2026 first
appeared as 6 admissions and settled at 437.

That matters more than it sounds, and it comes back later.

## The model

A damped trend on the log scale, with the predictive distribution built out of
the model's own past errors. Three facts drive it:

**The level dominates.** Next week looks like this week. The CDC's baseline
forecasts exactly that and is genuinely hard to beat.

**The trend is real but treacherous.** Growth carries information, and a model
that ignores it is late at every turning point. A model that extrapolates it
naively sails straight through the peak. So the slope is estimated over eight
weeks of log admissions, shrunk toward the national signal, and damped
geometrically with horizon.

**The spread is the score.** WIS is proper over 23 quantiles, so calibration
matters as much as the point forecast. Rather than assume a distribution, the
predictive quantiles come from the empirical distribution of this model's own
past errors at the same horizon and a similar activity level, using the 250
nearest residuals in log-level space.

That last detail replaced fixed activity buckets, and the reason is measurable:
the original top bucket was unbounded, and on the training seasons it spanned a
factor of 10 to 24. A state at 4,000 admissions was drawing its uncertainty from
states at 200. Switching to nearest neighbours improved worst-fold skill from
0.8540 to 0.8301, consistently on both training seasons.

## The protocol, and the mistake

2023-24 and 2024-25 are for fitting and choosing. **2025-26 was sealed.**
Forecasts are generated week by week from `hub.snapshot(as_of)`, which rebuilds
the data exactly as it stood on that Wednesday, so the model never sees a
revision it could not have had.

I still got it wrong. My first pass calibrated on 2023-24, scored 320
configurations on 2024-25, and took the winner. That winner scored **97.04** on
2024-25 against **145.55** for the CDC baseline and **100.41** for the CDC's own
ensemble. It looked like a model that would have placed near the top of that
season.

On the holdout it scored 97.76 against the baseline's 97.89. A relative WIS of
**0.999**. Identical to forecasting "next week looks like this week".

Four hyperparameters chosen against one season is a sample size of one. So I
rebuilt the selection as leave-one-season-out across both training seasons,
keeping the configuration that holds up on the worse fold rather than the one
that wins on either. That is in [benchmarks/tune_cv.py](benchmarks/tune_cv.py).

And the honest punchline: **cross-validation barely moved the configuration**
(worst-fold skill 0.8484 against 0.8540). The hyperparameters were never the
problem. What actually explains it is this measurement:

| Season | how much a damped trend beats a flat forecast |
|---|---|
| 2023-24 | **-0.3%** (not at all) |
| 2024-25 (what I tuned on) | **+14.3%** |
| 2025-26 (the holdout) | **+3.2%** |

The model's entire mechanism had a large edge in the one season I tuned on and
almost none in the season it was tested on. The advantage was a property of the
season, not of the model. That is the single most useful thing I learned here,
and no amount of hyperparameter search would have told me.

## Where it landed

Scored against the same final ground truth, on the same 5,616 tasks, as everyone
else:

| | WIS | relative WIS | rank |
|---|---|---|---|
| CMU-TimeSeries (best full-season model) | 59.72 | 0.591 | 3 |
| FluSight-ensemble (the CDC's own) | 66.24 | 0.677 | 16 |
| **harmattan** | **89.01** | **0.909** | **36 of 59** |
| FluSight-baseline | 97.89 | 1.000 | 47 |

Among the 46 models that forecast at least three quarters of the season, it is
30th. It beats the CDC's reference model by 9.1% and is well behind the leaders.
I would rather publish that with the reasoning attached than tune until a
flattering number appears.

**I evaluated the holdout twice**, and both are above: once with the
single-season configuration (97.76, rank 47) and once after fixing the selection
protocol and the spread estimator (89.01, rank 36). Only the first was truly
blind. Everything I changed between them was justified on training-season
evidence alone, but a holdout looked at twice is not a holdout looked at once,
and that should be stated rather than assumed.

## Why it loses

![Where the score comes from](assets/anatomy.svg)

WIS splits exactly into what you paid for being vague and what you paid for
being wrong in each direction. The three parts sum to the total to within
3e-14, which is a test.

![Always a step behind](assets/lag.svg)

The model is always behind the curve. On weeks when admissions were rising it
paid 130 points of underprediction three weeks out against 6 for overpredicting.
On weeks when they were falling that reverses. Damping is what stops the model
chasing a rise straight through the peak, and it is also exactly what makes it
late in both directions. The same signature appears on the training seasons, so
this is the mechanism rather than the season.

![Every forecast, and where it landed](assets/season.svg)

You can watch it happen: the beams chase the peak and then overshoot on the way
down.

![Calibration at all 23 levels](assets/comb.svg)

Coverage is the half of forecasting a single accuracy number hides. The 50%
interval holds 46.9% and the 95% holds 90.2%, so the intervals are slightly too
narrow, and the median sits a little low at 45.4%.

## The score itself

![The weighted interval score](assets/wis.gif)

Built from one real forecast this repository made: Oregon, one week ahead, 24
January 2026. Predicted median 206, actual 432. Every number on screen is what
[harmattan/scoring.py](harmattan/scoring.py) returns.

Two definitions of WIS are implemented, the interval decomposition from Bracher
et al. and twice the mean pinball loss, and a test checks they agree to 1e-9
over 200 random forecasts. (Source: [assets/manim_wis.py](assets/manim_wis.py),
video in [assets/wis.mp4](assets/wis.mp4).)

## Things that did not work, and what they cost

**Correcting for the reporting shortfall.** Given that the most recent week is
short by a median of 8%, undoing that before fitting the trend should help. It
did not. Correcting the recent weeks lifts the level and steepens the fitted
slope, and the damped trend then extrapolates the inflated slope forward, so the
correction gets counted once per horizon step: neutral at horizon 0, 2.4% worse
at horizon 3. Correcting only the anchor and leaving the slope alone halved the
damage but still did not help. With the final configuration it moved worst-fold
skill by under 1% and flipped sign between folds, which is noise. The estimator
is in the code, switched off, with the numbers written down.

**Ensembling the trend model with a flat one.** Since the trend's edge is
season-dependent, hedging looked obvious. Pure trend won on both folds at every
weight I tried.

**Using the ED-visit signal.** The hub ships emergency-department visit
proportions, a leading indicator that strong teams use. It has vintage history
for 2025-26 only and none for either training season, so using it honestly would
mean either leaking revised data into a backtest or developing on the sealed
season. Left alone.

## Three bugs in the data, and one in my own code

- **Missing surveillance values.** 36 cells in the ground truth and 2,334 in the
  history are jurisdictions that did not report that week. One NaN inside a
  residual pool makes `np.quantile` return NaN for that whole pool, so the model
  emitted NaN interval bounds and coverage silently collapsed. The only symptom
  was 50% intervals covering 27% of outcomes. Fixing it took WIS from 144.3 to
  112.0.
- **Duplicated vintages.** Two of the 96 data snapshots carry duplicate rows.
  One is duplicated wholesale. The other has 256 genuinely conflicting pairs,
  including Alabama's week ending 2026-01-24 appearing as both 8 and 248.
  Repeated weeks inside a location's series corrupt the trend. I picked the
  resolution rule by measurement: keeping the last occurrence gives a median
  absolute error of 1.0 against the final values with 120 exact matches,
  keeping the first gives 9.5 with none.
- **Wrong data vintage for scoring.** The difference between "close" and exact.
- **My own score decomposition was labelled backwards.** I had the penalty for
  the truth landing below the interval named "underprediction" when it is
  overprediction. That inverted a conclusion I had already written down about
  which way the model was failing. Caught it while pulling a real example for
  the animation, fixed the names, and pinned the semantics in
  `test_components_name_the_right_side`.

## Running it

```bash
pip install numpy pandas pyarrow
bash data/get_data.sh                       # ~2 GB clone of the CDC hub

python tests/test_scoring.py                # 14 scoring contracts, no data needed
python tests/test_submit.py                 # 7 submission-format contracts
python tests/test_pipeline.py               # 11 data and backtest contracts

python benchmarks/score_season.py           # score all 59 models, ~50s
python benchmarks/reproduce_leaderboard.py  # check against the CDC's table
python benchmarks/tune_cv.py                # leave-one-season-out selection
python benchmarks/holdout.py                # the sealed season, scored once
python assets/make_visuals.py               # the six figures
```

32 tests. The scoring and submission contracts are pure functions of numbers and
run in CI; the pipeline tests need the hub clone and run locally.

## Layout

- [harmattan/scoring.py](harmattan/scoring.py) WIS two ways, pinball loss,
  interval score, coverage, the decomposition, pairwise relative WIS
- [harmattan/hub.py](harmattan/hub.py) reading the hub, and `snapshot(as_of)`,
  which is what makes the backtest honest
- [harmattan/backtest.py](harmattan/backtest.py) walking a season week by week
- [harmattan/models.py](harmattan/models.py) the forecaster, the backfill
  estimator, the ablations
- [harmattan/submit.py](harmattan/submit.py) building and validating a file the
  hub will accept
- [benchmarks/](benchmarks/) scoring, reproduction, selection, holdout

## Papers

- Bracher, Ray, Gneiting, Reich (2021), *Evaluating epidemic forecasts in an
  interval format*, PLoS Computational Biology.
  [arXiv:2005.12881](https://arxiv.org/abs/2005.12881). Where WIS comes from,
  and both of the equivalent definitions implemented here.
- Gneiting and Raftery (2007), *Strictly proper scoring rules, prediction, and
  estimation*, JASA. Why a proper score cannot be gamed by hedging the spread.
- Mathis et al. (2024), *Evaluation of FluSight influenza forecasting in the
  2021-22 and 2022-23 seasons*, Nature Communications.
  [Paper](https://www.nature.com/articles/s41467-024-50601-9). How the hub
  evaluates, and how hard the baseline is to beat.
