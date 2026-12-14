# HANDOFF: start here (Tandem model challengers, week of the Dec 17 demo)

_Last updated: 2026-12-13 late evening. Branch `feat/v6-calibration` of Alex's fork `alexxu2027/tandem-model`._

## Where things stand

- **v6 is the champion and live on Tandem-App main** (PR #15 merged 2026-12-13). The calibration check
  (`model/run_v6_calibration.py`, report in `model/output/v6_calibration_report.md`) passed both
  models: Brier better in 10 of 10 day splits, 95% range below 0, calibration error slightly lower.
- Maxson's repo PR (`maxsondcook/tandem-model` #1) is still open. Alex has read-only access there.
  Nothing this week depends on it.
- **The test rules are fixed in `docs/model-challengers-protocol.md`. Read it first and don't change
  it** (any change gets a dated note and a re-score of every challenger). In short: few inputs chosen
  in advance, same splits/seeds/settings as `run_v6_inputs.py`, only inputs the app can know when it
  predicts, pass = 8+ of 10 splits + 95% range below 0 + rush-hour tight not worse + weekly rounds not
  worse + calibration, then a once-only final exam on Dec 2-12. Freeze: Wed Dec 16 noon.

## Now: challenger A, weather (code done, full run started 2026-12-13 late evening)

- Code: `model/v7_weather.py` (Open-Meteo archive, 30 areas, UTC, cached in `model/cache/weather.parquet`,
  Oct 13 - Dec 13, no gaps) and `model/run_v7_weather.py` (variants `champion` and `weather`).
- Hour rule: arrival time rounded down to the hour, the same as the app's `hours_covering`.
  Checked: temperature peaks at 19:00 UTC (2-3 PM in New York), so times line up.
- Smoke run passed (`model/output/v7_weather_smoke.log`). Full run log: `model/output/v7_weather.log`,
  scores in `model/cache/v7_weather/`; rerun the same command to resume, `--report` to rebuild the report.
- **Result (full run, 2026-12-13, ~25 min):** bikes model passes the splits (9 of 10, range -0.0073 to -0.0001, weekly better); docks model fails narrowly (9 of 10 but range -0.0071 to +0.0003). Gains are about 0.3% of error, on observed weather. Alex agreed (Dec 13): don't ship weather; champion stays v6. Bikes calibration not run.
- **Challenger B is untestable**: no full-street-closure records for Oct 14 - Dec 12 in either events
  dataset (note in the protocol). Challenger C (FloodNet): 161 flood events at 73 sensors in the window,
  86 of them on Nov 12, none after Nov 22 (so none in the final exam); sensor locations are in `kb2e-tjy3`.
  Waiting on Alex: try C or stop challengers.
- Was to do: read `model/output/v7_weather_report.md`; if it passes the splits, run calibration
  (copy `run_v6_calibration.py`); then challenger B (events).

## Original plan for challenger A (for reference)

Inputs (exactly these three): rain in the arrival hour (mm), temperature (F), wind (mph).

1. **History.** Open-Meteo historical hourly (archive API, keyless) for Oct 14 - Dec 1, plus Dec 2-12
   for the final exam, at one point per area (`v2_situation.fit_areas`, ~30 areas) or per borough
   (fewer calls; fine for weather). Cache to `model/cache/weather.parquet`. Times: request
   `timezone=America/New_York` and check DST (Nov 1) lines up with the panel's times.
2. **Join.** The rows `R` are (station, prediction time, horizon `h`). Weather goes at the
   **arrival hour** = prediction time + h. Look at `v6_inputs.row_slots` / `row_features` for how
   per-row inputs are built, and add a weather group the same way (new `GROUPS`/`VARIANTS` entries,
   e.g. variant `weather` = v6 inputs + the three weather columns, for both models).
3. **Test.** Write `model/run_v7_weather.py` as a thin copy of `run_v6_inputs.py` with variants
   `champion` (v6 inputs) and `weather` only (fewer variants = shorter run). Smoke run first
   (`--smoke`), then the full run unattended (~40-80 min).
4. **Calibration** with the same method as `run_v6_calibration.py` if it passes step 3.
5. **Report** in `model/output/v7_weather_report.md`. Say plainly that the training used observed
   weather while the app will use a forecast, so the gain is a best case.

Then challenger B (events), then C (flooding) only if time allows: details in the protocol.
If a challenger wins, shipping it to the app means a new export (copy `export_v6_app.py`) and the
app computing the same inputs live (Tandem-App `app/weather.py` already fetches the hourly forecast).

## How to run things on this desktop

- Workspace: `C:\tandem` holds `tandem-data` (dock history, through 2026-12-10 locally; `git pull`
  for more) and this clone with `.venv` and caches (`model/cache/v6`, ~1.2 GB, reused).
- Run long jobs through cmd so PowerShell 5.1 doesn't turn stderr into errors:
  `cmd /c ".venv\Scripts\python.exe -u model\<script>.py > model\output\<name>.log 2>&1"`.
  From Git Bash: `cmd //c "..."` with doubled backslashes.
- Keep `core.autocrlf=false` (CRLF breaks LightGBM's trees.txt).
- Tandem-App checks: `PYTHON="$(cygpath -m -s "$PWD/.venv/Scripts/python.exe")" bash scripts/check.sh`
  from `C:\Users\Alex Xu\code\Tandem-App` (after `npm --prefix frontend ci` if packages changed).

## Not done / not checked

- Live Railway site checked 2026-12-13 night: runs main 73e7110 (v6), Google on, feed fresh; three real
  plans OK (cobblestone/safer picks a different bike route with notes); full app check and 65 ride tests pass.
  Google budget is $0.50/day: about 7 route-matrix + 2 route calls per plan, so roughly 50 plans a day
  before the app falls back to straight lines. Worth raising for demo day (Alex/Maxson's call).
- Challengers stopped (Alex, Dec 13): C not built; v6 is final for the demo.
- The weekly retrain still builds v5 only (Maxson's repo).
