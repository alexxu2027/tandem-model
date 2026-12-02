# Tandem model v2: design

## Why

v1 answers one fixed question: "how many free docks will this station have in 30 minutes?", and
only for weekday 4-7 PM. The app has to fake every other arrival time by scaling that answer.

**v2 is an updated version of the same model:** it still predicts **the number of free docks**, but
for the rider's **actual arrival time**, and it uses more specific information about **when**
(time of day, day of week) and **where** (area, the station's own habits).

## Scope (decided by the user, 2026-12-02)

- **v2 = the count model only.** It predicts free docks at arrival.
- **Later (v3, separate plan):** a chance model ("% chance of a free dock"), expected trip time
  with the 2-minute tie-breaker, and showing dock count now, % chance and arrival time together.
- **Model family: linear regression** (agreed by the user).
- **Every modeling decision is made with the user:** at each decision checkpoint below, Claude
  stops, explains what is happening, and lists the options with pros and cons and no
  recommendation, plus "See your suggestion" and "Other".

## Goals

1. Predict free docks *h* minutes from now for the rider's actual arrival time.
2. Add more specific when/where information (exact form decided at the checkpoints).
3. Test honestly and compare against v1 on the same test rows.
4. Ship it in Tandem-App: the planner and rerouting use v2's predicted docks at arrival.

## Non-goals

- No chance model, logistic regression or expected-trip-time decision in v2 (that's v3).
- v1 is not changed: `model/dock_regression.py`, `app/model.py`, `app/model_v1.json` and their
  tests stay exactly as they are.

## Anti-goals

- A model that looks better only because test rows leak information from training rows.
- Features computed from test days (for example station habits).

## Constraints

- Data: `tandem-data` next to `tandem-model` (or `TANDEM_DATA`). Already loaded by
  `model/v2_data.py` (Task 1, committed): 33.7M rows, 2,504 stations, Oct 14 - Dec 2, 2026.
- Training runs on a laptop: under about 4 GB RAM and about 10 minutes.
- The app applies the model from a JSON file (no pandas in the app), like v1.
- The app must be able to compute every feature from what its live feed keeps in memory.

## Open decisions (each asked at its checkpoint)

| # | Decision | Asked in |
|---|---|---|
| D1 | Which hours and days to train on | Task 2 |
| D2 | Which arrival times (horizons) to train on | Task 2 |
| D3 | How to split train and test | Task 2 |
| D4 | Docks only, or docks and bikes | Task 2 |
| D5 | How to define time-of-day groups | Task 3 |
| D6 | How to define day types | Task 3 |
| D7 | How to define areas | Task 3 |
| D8 | Whether and how to use a per-station habit | Task 3 |
| D9 | What the regression predicts (future count, or change from now) | Task 4 |
| D10 | How arrival time enters the model | Task 4 |
| D11 | How the groups enter the model | Task 4 |
| D12 | Which input features to include | Task 4 |
| D13 | Fitting tool (statsmodels vs numpy) | Task 4 |
| D14 | Which error measures and comparisons to report | Task 5 |
| D15 | Which version to ship, after seeing results | Task 6 |
| D16 | How the app decides with predicted docks (keep the 3-dock rule or change it) | Task 8 |

Each decision and its reason is recorded in the plan's progress ledger and in the README.

## Later ideas (not v2)

v3 (decided): predicted bikes at the pick-up dock, the chance model and expected trip time. Later: weather, events, neighbouring stations.
