# Tandem model v2: design

## Why

v1 answers one fixed question: "how many free docks will this station have in 30 minutes?", and
only for weekday 4-7 PM. The app has to fake every other arrival time by scaling that answer, and
it decides with a fixed rule (fewer than 3 predicted docks → go elsewhere). That rule is wrong at
the edges: a rider 1 minute from a dock with 2 free spots should go, because almost nothing can
change in a minute.

v2 predicts for the rider's **actual arrival time**, says **how sure** it is, and decides by
**expected minutes lost**, not by a fixed threshold.

## Goals

1. **Arrival-time predictions.** Predict free docks (and, with the same method, available bikes)
   *h* minutes from now for any *h* from 0 to 45.
2. **Chance of a free dock.** Turn each prediction into P(at least one free dock on arrival)
   (or one bike, at the pick-up dock), with uncertainty that grows with *h*.
3. **Expected-time decisions.** Go to a dock unless the expected minutes lost there
   (P(full) × the cost of finding the next dock) exceed the cost of heading elsewhere now.
4. **More of the data.** Use all hours and all days, with time-of-day, weekday/weekend, a
   5-minute trend and a per-station "habit" (how that station usually changes at that hour).
5. **Honest testing.** Train on earlier days and test on the most recent 14 days. Report error by
   horizon, calibration of the probabilities, and minutes lost per trip against v1.
6. **Shipped in Tandem-App.** The app applies v2 from JSON files (no pandas in the app), the
   planner and rerouting use probabilities and expected minutes, and the page shows the chance.

## Non-goals

- No gradient boosting or neural nets: v2 stays in the regression family so it can be explained
  in class and applied from a JSON of numbers. (Stretch goal only if regression stops improving.)
- No weather or neighbouring-station features in this round. They are listed as later ideas.
- v1 is not changed: `model/dock_regression.py`, `app/model.py`, `app/model_v1.json` and their
  tests stay exactly as they are.

## Anti-goals

- A model that looks better only because of the split (neighbouring 5-minute rows leaking
  between train and test). The time-based split is mandatory.
- Station habits computed from test days (leakage). Habits use training days only.
- Decisions that flip back and forth mid-ride between two similar docks.

## Constraints

- Data: `tandem-data` checkout next to `tandem-model` (or `TANDEM_DATA`), files
  `citibike/station_status/<YYYY-MM-DD>/<HHMMSS>.csv` (each file starts with every station, then
  only changed rows) and `citibike/stations/<YYYY-MM-DD>.csv`. Times are UTC.
- Training runs on a laptop: sample rows so a full run stays under ~4 GB RAM and ~10 minutes.
- The app side must reproduce the features exactly from what `app/live.py` keeps in memory.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | **One model with the horizon as an input**, predicting the *change* in docks, with every feature multiplied by *h* | One set of numbers covers every arrival time; prediction is exactly "no change" at h = 0. Needs interaction terms. **Chosen.** |
| B | One v1-style model per horizon (5, 10, ... 45) and interpolate | Simple to explain, but 9 models to ship and no clean answer between horizons. |
| C | Keep v1 and scale its 30-minute change (what the app does today) | No retraining, but wrong for short horizons and gives no uncertainty. Kept only as the baseline. |

For uncertainty: a second regression predicts the size of the error (|residual|) from the
horizon and how volatile the station is, assuming roughly normal errors. Chosen over quantile
regression because it is one more least-squares fit and easy to apply in the app.

## The model (decided)

Inputs for a station at a moment: count now `n` (docks or bikes), `capacity c`, horizon `h`
(minutes), `n_5ago`, `n_15ago`, local New York time, the station's habit rate.

Derived values:

- `trend5 = (n - n_5ago) / 5`, `trend15 = (n - n_15ago) / 15` (per minute; 0 when unknown)
- `habit` = the station's average change per minute for its day type (weekday/weekend) and
  local hour, from training days; 0 when unknown
- `fill = n / c`, `hour_sin`, `hour_cos` from local time of day, `weekend` = 1 on Sat/Sun

**Mean model** (target: `n_future - n`, no intercept, every term scales with h):
`h`, `trend5_x_h`, `trend15_x_h`, `habit_x_h`, `fill_x_h`, `hour_sin_x_h`, `hour_cos_x_h`,
`weekend_x_h`. Predicted count = clamp(n + predicted change, 0, c).

**Spread model** (target: |actual - predicted change|, no intercept):
`sqrt_h`, `abs_trend15_x_sqrt_h`, `abs_habit_x_sqrt_h`, `capacity50_x_sqrt_h` (c / 50 × √h).
σ = √(π/2) × predicted |error|, at least 0.3.

**Chance of at least one:** P = 1 − Φ((0.5 − (n + predicted change)) / σ).

**Decision** (used in evaluation; the app uses real travel times instead of the straight-line
estimates): with `m` = metres to the nearest other station,
`full_penalty = m·1.3/230 + 0.5·m·1.3/80 + 1` minutes and `divert_penalty = 0.5·m·1.3/80`.
Go if P(full) × full_penalty ≤ divert_penalty. Score: average minutes lost per arrival.

Docks and bikes are separate fits of the same design (`target = "docks"` or `"bikes"`).

## Outputs

- `app/model_v2.json`: features, both targets' mean and spread coefficients, training summary
  and test results.
- `app/station_habits_v2.json`: per station, per day type, 24 hourly rates for docks and bikes.
- `model/output/v2_results.csv` and charts: MAE by horizon (v1 vs v2), calibration, minutes lost.

## In Tandem-App

- `app/model_v2.py` applies the JSON files; tests pin it to the exported numbers.
- `app/live.py` keeps bikes as well as docks in its short history.
- The planner ranks docks by expected minutes (travel + P(full) × detour to the backup dock using
  the router's real times) and the pick-up dock by P(bike). Reroute only when the current dock's
  expected minutes exceed the best alternative's by more than 2 minutes.
- The page shows "93% chance of a free dock" (and of a bike at the pick-up).

## Left to the builder

Plot styling, exact sampling fraction (as long as the run fits the limits above), file-reading
speedups, and wording of log messages.

## Later ideas (not this round)

Neighbouring stations filling, weather (Open-Meteo), events, gradient boosting.
