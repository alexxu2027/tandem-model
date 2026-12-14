# Challenger A: weather at the arrival hour

Made by `model/run_v7_weather.py` under the rules in `docs/model-challengers-protocol.md`. Same rows, splits, seeds and tree settings as the v6 test; scores on the prediction as shipped (rounded toward now). Lower error is better. The baseline is the v6 champion.

**Best case, not a forecast test.** Training and scoring use the weather that was observed in the arrival hour. The app would use a forecast, which is less exact, so a real gain would be smaller than shown here.

## Docks model (free docks at the drop-off)

Day splits done: 10 of 10; weekly rounds done: 4 of 4.

| Inputs | Error (all) | Change vs champion | 95% range | Splits won | Rush-hour tight error | Change | Within 2 | Said yes, wasn't there | Weekly change | Passes the splits |
|---|---|---|---|---|---|---|---|---|---|---|
| champion | 0.8233 |  |  |  | 0.811 |  | 91.3% | 0.40% |  |  |
| weather | 0.8206 | -0.0027 | -0.0071 to +0.0003 | 9 of 10 | 0.801 | -0.010 | 91.3% | 0.40% | -0.0048 | no |
| docks_now | 0.8754 | +0.0521 | +0.0311 to +0.0712 | 0 of 10 | 0.836 | +0.025 | 90.7% | 0.40% | +0.0386 |  |

Share of the weather trees' gain: habit 51.3%, h 12.7%, n 11.6%, capacity 4.6%, hour_dec 3.8%, nbr_fill 3.3%, trend15 3.0%, nbr_t15 2.9%, temp_f 2.6%, wind_mph 2.1%, trend5 1.2%, rain_mm 0.6%, day_type 0.4%, missing_history 0.0%

## Bikes model (bikes at the pick-up)

Day splits done: 10 of 10; weekly rounds done: 4 of 4.

| Inputs | Error (all) | Change vs champion | 95% range | Splits won | Rush-hour tight error | Change | Within 2 | Said yes, wasn't there | Weekly change | Passes the splits |
|---|---|---|---|---|---|---|---|---|---|---|
| champion | 0.8388 |  |  |  | 0.818 |  | 91.0% | 0.23% |  |  |
| weather | 0.8359 | -0.0030 | -0.0073 to -0.0001 | 9 of 10 | 0.815 | -0.004 | 91.1% | 0.23% | -0.0048 | yes |
| docks_now | 0.8939 | +0.0551 | +0.0342 to +0.0744 | 0 of 10 | 0.872 | +0.053 | 90.5% | 0.21% | +0.0403 |  |

Share of the weather trees' gain: habit 50.1%, h 12.1%, n 6.9%, ebikes 6.1%, capacity 4.6%, trend15 3.8%, hour_dec 3.5%, nbr_fill 3.0%, nbr_t15 2.8%, temp_f 2.5%, wind_mph 1.9%, trend5 1.6%, rain_mm 0.7%, day_type 0.3%, missing_history 0.0%

`docks_now` is the count right now (what the Citi Bike app shows).
Passes the splits = beats the champion in 8+ of 10 day splits, 95% range below 0, rush-hour tight not worse, weekly rounds not worse. Still to come if it passes: calibration, then the once-only final exam on Dec 2-12.
