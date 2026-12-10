# Model v6 test: new inputs for the v5 trees

Made by `model/run_v6_inputs.py`. Same rows, splits and settings as the shipped v5 trees; scores on the prediction as shipped (rounded toward now). Lower error is better.

## Docks model (free docks at the drop-off)

Day splits done: 10 of 10; weekly rounds done: 4.

| Inputs | Error (all) | Change vs today | 95% range | Splits won | Rush-hour tight error | Change | Within 2 | Said yes, wasn't there | Weekly change | Passes |
|---|---|---|---|---|---|---|---|---|---|---|
| today | 0.8302 |  |  |  | 0.819 |  | 91.2% | 0.42% |  |  |
| neighbours | 0.8233 | -0.0068 | -0.0080 to -0.0058 | 10 of 10 | 0.811 | -0.008 | 91.3% | 0.40% | -0.0068 | yes |
| broken | 0.8298 | -0.0004 | -0.0007 to -0.0001 | 8 of 10 | 0.818 | -0.001 | 91.2% | 0.42% | +0.0002 | yes |
| all | 0.8228 | -0.0074 | -0.0085 to -0.0064 | 10 of 10 | 0.810 | -0.009 | 91.3% | 0.41% | -0.0070 | yes |
| docks_now | 0.8754 | +0.0452 | +0.0232 to +0.0650 | 1 of 10 | 0.836 | +0.017 | 90.7% | 0.40% | +0.0318 |  |

Share of the trees' gain, all inputs: habit 52%, h 13%, n 12%, capacity 5%, hour_dec 4%, nbr_t15 4%, nbr_fill 4%, trend15 4%, trend5 2%, bikes_disabled 1%, docks_disabled 0%, day_type 0%, missing_history 0%

## Bikes model (bikes at the pick-up)

Day splits done: 10 of 10; weekly rounds done: 4.

| Inputs | Error (all) | Change vs today | 95% range | Splits won | Rush-hour tight error | Change | Within 2 | Said yes, wasn't there | Weekly change | Passes |
|---|---|---|---|---|---|---|---|---|---|---|
| today | 0.8477 |  |  |  | 0.823 |  | 90.9% | 0.24% |  |  |
| neighbours | 0.8409 | -0.0067 | -0.0078 to -0.0058 | 10 of 10 | 0.820 | -0.003 | 91.0% | 0.23% | -0.0066 | yes |
| broken | 0.8477 | -0.0000 | -0.0005 to +0.0005 | 4 of 10 | 0.825 | +0.002 | 90.9% | 0.25% | -0.0002 | no |
| ebikes | 0.8455 | -0.0021 | -0.0027 to -0.0015 | 10 of 10 | 0.822 | -0.001 | 90.9% | 0.23% | -0.0004 | yes |
| all | 0.8385 | -0.0091 | -0.0101 to -0.0083 | 10 of 10 | 0.819 | -0.003 | 91.0% | 0.23% | -0.0081 | yes |
| docks_now | 0.8939 | +0.0463 | +0.0254 to +0.0656 | 1 of 10 | 0.872 | +0.049 | 90.5% | 0.21% | +0.0327 |  |

Share of the trees' gain, all inputs: habit 50%, h 12%, n 7%, ebikes 6%, capacity 5%, trend15 4%, hour_dec 4%, nbr_t15 4%, nbr_fill 3%, bikes_disabled 2%, trend5 2%, day_type 0%, docks_disabled 0%, missing_history 0%

`docks_now` is the baseline: the count right now (what the Citi Bike app shows).
Passes = beats today in 8+ of 10 day splits, 95% range below 0, rush-hour tight not worse.
