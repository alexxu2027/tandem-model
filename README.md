# Tandem model (v1)

The modeling code for Tandem, kept separate from the app repo
([Tandem-deployed-app](https://github.com/maxsondcook/Tandem-deployed-app)).
v1 is the group linear regression from the 11/19 presentation: it predicts how many
free docks a Citi Bike station will have 30 minutes from now, at weekday evening rush (4-7 PM).

## Layout

| Path | What it is |
| --- | --- |
| `model/dock_regression.py` | Trains v1 on the recorded Citi Bike data and compares it to a baseline |
| `model/output/` | Results table and baseline-vs-v1 chart from the last run |
| `model/README.md` | Data, features, split, decision rule and value assumptions |
| `app/model.py` | Applies the fitted model to a station snapshot (no pandas/statsmodels needed) |
| `app/model_v1.json` | Fitted coefficients written by the training script |
| `tests/test_model.py` | Tests for `app/model.py` |

## Data

Training reads from [tandem-data](https://github.com/alexxu2027/tandem-data), cloned next to
this repo (or point `TANDEM_DATA` at it):

    Tandem/
    ├── tandem-model/   (this repo)
    └── tandem-data/

## Run

    uv run model/dock_regression.py   # retrain; rewrites model/output/ and app/model_v1.json
    pytest                            # test the prediction code
