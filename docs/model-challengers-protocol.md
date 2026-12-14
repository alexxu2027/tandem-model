# Model challengers: test rules, written before any challenger is built

Written 2026-12-13, before any weather or event data was joined to the dock data. The rules below
don't change after we see results. If a rule turns out to be wrong, the change is written here
with its date and reason, and every challenger is re-scored under the new rule.

## Champion

**v6**: the v5 trees plus neighbouring docks (both models) and e-bikes (bikes model). It becomes
champion if it passes the calibration check (`model/run_v6_calibration.py`). Otherwise v5 stays.

## Challengers (in order; one group of inputs at a time)

| Name | Adds to the champion | History source |
|---|---|---|
| **A. weather** | Rain in the arrival hour (mm), temperature (F), wind (mph): three inputs, no more | Open-Meteo historical hourly, one point per area |
| **B. events** | Whether a permitted full street closure is active within 400 m of the dock at the arrival time (0/1), and minutes since it started | NYC Permitted Events (`tvpp-9vvx`, `bkfu-528j`), streets looked up once |
| **C. flooding** | Whether a FloodNet sensor within 400 m reports flooding at the arrival time (0/1) | FloodNet flood events (`aq7i-eu5q`) |

Subway suspensions are not tested: MTA's alert history (`7kct-peq7`) stops on 2026-08-12, before
our training weeks.

C is tested only if A and B are finished by Tuesday night. A challenger that wins is added to the
champion before the next one is tested (B is tested against v6+A if A wins).

## Guarding against overfitting

1. **Few inputs, chosen in advance.** Each challenger adds only the inputs listed above. We don't
   try variations (other cut-offs, other radii, extra weather columns) and keep the best one: every
   extra try is another chance to win by luck.
2. **Same everything else.** Same rows, day splits, weekly rounds, seeds and tree settings as the v6
   test (`model/run_v6_inputs.py`). No tuning of tree settings. Early stopping uses validation days
   taken from the training days only.
3. **Only what the app will know.** An input is allowed only if the app can know it at the moment it
   makes a prediction. Weather: in training we use the observed weather in the arrival hour; in the
   app it's the forecast for that hour. Forecasts are less exact than observations, so the training
   gain is an upper bound (noted in the result). Events: permits are published in advance, so they
   are known.
4. **Whole days and weeks held out.** Rows from the same day move together in every split and in the
   bootstrap, so a busy day can't leak between training and testing.
5. **A final exam nobody has looked at.** Dock history from **2026-12-02 to 2026-12-12** was not used
   to build v5, v6 or any challenger, and won't be used to choose anything during the week. Each
   finalist (the champion, and any challenger that passed) is scored on it **once**, at the end. A
   challenger that passed the splits but loses on the final exam does not ship.

## Pass rule (the same as the v6 test, plus calibration and the final exam)

A challenger replaces the champion only if all of these hold, for each model it changes:

- error lower in **at least 8 of 10** day splits;
- the bootstrap **95% range** of the error change is entirely below 0;
- rush-hour tight-dock error **not worse**;
- weekly rounds (train on earlier weeks, test on the next week) **not worse** on average;
- calibration: Brier no worse in 8 of 10 splits, ECE not worse by more than 0.005;
- **final exam** (Dec 2-12): error not worse than the champion.

## Deadline

Decision on Wednesday 2026-12-16 at noon. After that, no model change before the Thursday demo.

## Notes added after the rules were written

- **2026-12-13, challenger B cannot be tested.** Checked before any event data was joined to the docks.
  The historical dataset (`bkfu-528j`) has no "Full Street Closure" records after August 2026 (its
  Sep-Dec rows are almost all Parks events with closure type "N/A"), and the current dataset
  (`tvpp-9vvx`) drops past events, so its earliest full closure is 2026-12-13. Neither covers
  Oct 14 - Dec 12, the same problem as subway alerts. No rule changed; B is skipped.
- **2026-12-13, challenger A (weather) result.** Passed the splits for bikes, narrowly failed for docks
  (`model/output/v7_weather_report.md`). Alex decided not to ship it (a best-case ~0.3% gain that needs
  live forecast code two days before the freeze), so the champion stays v6 for any later challenger.
