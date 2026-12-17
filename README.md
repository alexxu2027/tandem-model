# Tandem model

The modeling code for Tandem, kept apart from the app
([Tandem-App](https://github.com/maxsondcook/Tandem-App)). The app ships **model v6** (since 2026-12-13),
which is v5's method with two more kinds of input: the fill and trend of the 5 nearest docks, and
e-bikes in the bikes model.

- **LightGBM trees** predict how many free docks a Citi Bike station will have when the rider
  gets there (5 to 60 minutes ahead), from docks now, the last 5 and 15 minutes' trend, the
  station's habit at that hour and day type, the time, and (from v6) the 5 nearest docks.
- A **% chance of room** comes from a table of the trees' real out-of-sample errors, bucketed by
  situation (day type x time block), trip length, docks now and how busy the station is.
- The app picks the drop-off dock by **expected trip time**: ride + walk, plus the chance of
  finding it full times the extra time to the best backup dock.

Every choice and its reason, with the scores of each version, is in
[docs/model-v2-decisions.md](docs/model-v2-decisions.md).

## Versions

| Version | What it is | Status |
|---|---|---|
| v1 | Group linear regression from the 11/19 presentation (weekday 4-7 PM, 30 min ahead) | Kept for comparison only |
| v2 | Regression on all hours with situations and station habit | Replaced by v3 |
| v3 | Count model on all data, rounded toward docks now | Kept as the trees' rival |
| v4 | Gradient boosted trees (LightGBM) | Wins on error; ships inside v5 |
| v5 | Trees + error-pool % + expected-time dock choice, tested in a simulation | Replaced by v6 (2026-12-13) |
| v6 | v5 plus the 5 nearest docks' fill and trend, and e-bikes (bikes model); calibration checked | **In the app** |
| v7 (weather) | v6 plus rain, temperature and wind at the arrival hour | Tested 2026-12-13, not shipped: the docks model narrowly failed the test |

## Layout

| Path | What it is |
|---|---|
| `model/v2_*.py`, `model/v3.py`, `model/v4_gbt.py`, `model/v5_*.py` | Each version's model code |
| `model/run_*.py` | Fit and score each version; results go to `model/output/` |
| `model/export_v5_app.py` | Builds the app's files: `trees.txt`, `tables.npz`, `meta.json`, `check.json` |
| `model/v6_inputs.py`, `model/run_v6_inputs.py` | v6's extra inputs and the test that chose them (report: `model/output/v6_inputs_report.md`) |
| `model/run_v6_calibration.py` | Checks that v6's % chances match what happened (report: `model/output/v6_calibration_report.md`) |
| `model/export_v6_app.py` | Builds v6's app files (`model/output/app_v6/`, copied to Tandem-App's `app/model_v6*`) |
| `model/v7_weather.py`, `model/run_v7_weather.py` | The weather test (report: `model/output/v7_weather_report.md`) |
| `docs/model-challengers-protocol.md` | The rules every new model had to pass, fixed before testing |
| `model/retrain_weekly.py` | The weekly retrain: rebuild everything, check the newest week, write the files and a report |
| `.github/workflows/weekly-retrain.yml` | Runs the retrain every Wednesday and opens a pull request on Tandem-App |
| `model/dock_regression.py`, `app/` | v1 (training script and the applied coefficients), for comparisons |
| `tests/` | pytest tests for every version and the retrain |
| `docs/model-v2-decisions.md` | Decisions, scores and status |

## Data

Training reads from [tandem-data](https://github.com/alexxu2027/tandem-data) (a snapshot of every
station every 5 minutes since 2026-10-14), cloned next to this repo or pointed at with `TANDEM_DATA`:

    Tandem/
    ├── tandem-model/   (this repo)
    └── tandem-data/

Holidays (`run_v3.HOLIDAYS`: Thanksgiving Thu/Fri, Dec 24/25, Dec 31, Jan 1) are left out of the
scores and the % table.

## Run

    python -m venv .venv && .venv/bin/pip install -r requirements-v2.txt
    .venv/bin/python -m pytest -q tests                                   # tests
    .venv/bin/python model/export_v5_app.py --to ../Tandem-App/app/model_v5   # rebuild v5's app files
    .venv/bin/python model/export_v6_app.py                                   # rebuild v6's app files
    .venv/bin/python model/retrain_weekly.py --data ../tandem-data --work /tmp/retrain --out /tmp/retrain/app_v5

A full rebuild takes about 12 minutes and 3.5 GB of memory on all 7 weeks.

## Weekly retrain

Every Wednesday at 10:00 UTC, GitHub Actions rebuilds v5 on every whole recorded day. It checks that
the newest week, predicted by a model trained on the weeks before it, scores within 15% of the usual
(median of earlier weeks) on docks error, Brier score and minutes lost. If the check and the app's
tests pass, it opens a pull request on Tandem-App. Merging that pull request deploys it on Railway.
It can also be started by hand from the Actions tab ("Run workflow").

The retrain still rebuilds v5. Moving it to v6 is the next step; until then, v6 is frozen at its
Oct 14 - Dec 1 training.
