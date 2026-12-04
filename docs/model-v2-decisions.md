# Model v2: decisions

Model v2 is an updated version of the group's v1 regression. It still predicts **how many free
docks a station will have**, but now for the rider's **actual arrival time** (not always
30 minutes), at **any time of day**, using more specific information about **when** and **where**.

Each decision below records what we chose, why, and what we looked at to decide.

> **Version plan (2026-12-03):** the count model as first built here is **v2**. The tweaks decided
> on 2026-12-03 (all data, 70/30 day splits with a weekly check, habit from training days,
> traffic-type groups, rounding toward now) make **v3**. **v4** is a **gradient boosted trees** count
> model, scored against v3 on the same splits (decided 2026-12-03). **v5** is the simulation that turns
> the winning count model's prediction into a **range and a % chance of an open dock**. Bikes at the
> pick-up dock, trip time and "just walk" come after v5.

| # | Decision | Status |
|---|---|---|
| D1 | Which hours and days to train on | ✅ Decided |
| D2 | Which arrival times to train on | ✅ Decided |
| D3 | How to split training and test data | ✅ Decided (changed 2026-12-03: 70/30 by day + weekly check) |
| D4 | Docks only, or docks and bikes | ✅ Decided (bikes added 2026-12-04) |
| S1 | How many starting moments become training rows | ✅ Decided (changed 2026-12-03: all data) |
| D5 | Time-of-day blocks | ✅ Decided |
| D6 | Day types | ✅ Decided |
| D7 | Areas | ✅ Decided |
| D7b | Traffic-type groups as a challenger to areas | ✅ Tested: tie, v3 keeps the 30 areas |
| D8 | Station habit | ✅ Decided |
| D9 | What the regression predicts | ✅ Decided |
| D10 | How arrival time enters | ✅ Decided |
| D11 | How the groups enter | ✅ Decided |
| D12 | Which inputs | ✅ Decided |
| C1 | Inputs that never vary inside a group | ✅ Decided |
| D13 | Fitting tool | ✅ Decided |
| R1 | Weekly retraining after shipping | ✅ Automated (2026-12-04): GitHub Actions, pull request on Tandem-App |
| D14a | Round predictions toward docks now (v3) | ✅ Decided (2026-12-03) |
| v3 | Fit and score v3 on all data | ✅ Done (2026-12-03), results below |
| v4 | Gradient boosted trees vs v3 | ✅ Done (2026-12-03): trees win on error, tie on minutes lost; both go into v5 |
| v5 dock | How the app picks the drop-off dock | ✅ Decided (2026-12-03): expected time with the trees' % |
| v5 app | Trees + % table in Tandem-App | ✅ Deployed on Railway (2026-12-04), with the drop-off dock picker |
| D14–D16 | Scoring, which version to ship, how the app decides | ✅ Done: Brier + minutes lost (v5), trees ship, expected trip time |
| D4b | Bikes at the pick-up dock | ✅ Built (2026-12-04): same pipeline, check passed, calibrated |
| T1 | Near-ties between docks | ✅ Decided (2026-12-04): 0.5 min window, then higher %, then shorter walk |
| H1 | Holidays left out of scores and the % table | ✅ Decided (2026-12-04): Thanksgiving Thu/Fri, Dec 24/25, Dec 31, Jan 1 |

---

## D1: Train on all hours and all days, broken into blocks ✅

**What we're doing:** v1 only learned weekday 4–7 PM. v2 learns from **every hour of every day**,
so it works whenever someone rides. To keep quiet hours from blurring the busy ones, the day is
**broken into blocks**, and the model learns a separate pattern for each.

**How we broke up the day:** we looked at the historical data (Oct 14 – Dec 1, 2026) and measured
the **average number of docks changing (bikes in + out) per station per hour**. The busy and quiet
periods are clear, and weekdays and weekends look completely different:

```
Docks changing per station per hour
           12a  2a  4a  6a  8a  10a 12p  2p  4p  6p  8p  10p
weekday    1.3 0.4 0.4 2.0 5.6  3.3 3.5 4.1 5.1 5.9 3.8  2.8
weekend    2.3 1.3 0.6 0.7 2.3  4.1 5.0 5.2 5.2 4.5 3.3  2.4
```

- **Weekdays** have two rush peaks (8 AM and 5–6 PM) with a calmer midday between them.
- **Weekends** have **no rush hours**: activity builds slowly from about 9 AM to a long afternoon
  plateau and fades in the evening. Saturday nights keep midnight busier than on weekdays.

**The blocks:**

| Weekday block | Hours | What happens |
|---|---|---|
| 🌙 Overnight | 12 AM – 6 AM | Very quiet (0.3–1.3 docks/hour) |
| 🌅 Morning rush | 6 AM – 10 AM | Peaks at 8 AM (5.6 docks/hour) |
| ☀️ Midday | 10 AM – 4 PM | Steady (3.2–4.5) |
| 🌆 Evening rush | 4 PM – 8 PM | The busiest, peaks at 5 PM (6.2) |
| 🌃 Evening | 8 PM – 12 AM | Winding down (2.1–3.8) |

| Weekend block | Hours | What happens |
|---|---|---|
| 🌙 Overnight | 12 AM – 9 AM | Quiet, slow start |
| ☀️ Daytime | 9 AM – 7 PM | Long plateau (4–5 docks/hour) |
| 🌃 Evening | 7 PM – 12 AM | Winding down, busier late than weekdays |

These first blocks were refined in D5 and D6 below.

---

## D2: Train on every 5 minutes from 5 to 60 ✅

**What it means:** each training row asks "how many docks will be free **h minutes** from now?",
with the answer taken from what really happened h minutes later. Minutes ahead (h) is an input
to the model, so after training it can predict for **any** arrival time in the trained range
(for example a 13-minute ride), not just the values it was trained on.

**Example:** W 42 St at 5:00 PM has 12 docks free, having lost 3 in the last 15 minutes. That one
moment becomes several training rows:

| Minutes ahead (h) | 5 | 10 | 15 | … | 30 | … | 45 |
|---|---|---|---|---|---|---|---|
| Docks at that time (the answer) | 11 | 10 | 9 | … | 6 | … | 4 |

At ride time, Google gives the travel time (say 13 minutes), the app plugs h = 13 into the
formula, and gets "about 9 docks when you arrive".

**How long real rides are:** Citi Bike's public trip history for October 2026 (5.09 million
rides, the month our recordings start) shows where ride lengths actually fall:

![Ride length distribution, October 2026](images/ride_length_pmf.png)

| Ride length | Share of rides | | Ride length | Share of rides |
|---|---|---|---|---|
| 0–5 min | 21.4% | | 30–35 min | 2.2% |
| 5–10 min | **32.5%** | | 35–40 min | 1.3% |
| 10–15 min | 19.2% | | 40–45 min | 0.8% |
| 15–20 min | 10.8% | | 45–50 min | 0.5% |
| 20–25 min | 6.2% | | 50–55 min | 0.3% |
| 25–30 min | 3.7% | | 55–60 min | 0.2% |
| | | | 60+ min | 0.8% |

- Median ride: **9.3 minutes**. 90% of rides are under **25 minutes**.
- Longer than 30 minutes: **6.2%**. Longer than 45: **1.8%**. Longer than 60: **0.8%**.
- Members ride shorter (median 8.7 min) than casual riders (12.5 min).
- The app's arrival time at the drop-off dock also includes the **walk to the pick-up dock**
  (usually 1–5 minutes), so the times the model is asked about run a little longer than ride
  lengths alone.

**Decided: every 5 minutes from 5 to 60** (5, 10, 15 … 60: 12 arrival times).

- **Why go past 45:** long trips (for example Manhattan to Queens) often end where docks are spread
  out, so a wrong first suggestion can mean a long detour. Those trips need real predictions.
- **Why auto-refresh doesn't make long trips unimportant:** each refresh gets more accurate as
  the rider gets closer, which fixes mistakes in dense areas, but in sparse areas a bad first pick
  can send the rider the wrong way before the refresh catches it.
- **Trips over 60 minutes** (0.8% of rides) use the 60-minute prediction.
- **Safeguard:** only about 1% of rides are 45–60 minutes, and those rows are noisy. Task 5
  reports error **by trip length** and compares the common 5–25 minute trips against a model
  trained on 5–45. If the longer range makes common trips worse, that's a new checkpoint.

---

## D3: How to split training and test data ✅

**Why not a random split:** neighbouring rows share the same answer. A training row at 5:00 PM
asking about 35 minutes ahead and a test row at 5:05 PM asking about 30 minutes ahead are both
asking "how many docks at **5:35 PM**?" A random split puts rows like these on both sides, so the
test partly checks answers the model already saw. The score looks better than the model really
is. Splitting by time stops this: everything tested happens after everything trained on.

**Decided (2026-12-03): repeated 70/30 splits of whole days as the main score, with the weekly
rolling test below as a check.**

- **Main score (matches the class's 70/30):** inside every week, about 5 of the 7 days go to
  training and 2 to testing, picked at random but so that every day type gets tested. Whole days
  are split, never single rows, so neighbouring rows can't land on both sides. Training rows
  whose answer falls on a test day are dropped (an 11:30 PM row asking 45 minutes ahead).
  This is repeated with about **10 different random day splits**, so the result is a range of
  scores ("v2 beats v1 in 10 of 10 splits"), not one lucky or unlucky number. The splits also
  feed the significance test of the improvement.
- **Its weak spot:** the model trains on some days that come *after* test days, which can't
  happen in real use, and neighbouring days share weather, events and broken stations. So
  these scores may look slightly too good.
- **The check:** the weekly rolling test below never uses the future and is exactly how the app
  will run (retrain weekly, predict the next week). If v2 also wins there, the result holds.
- **Station habit (D8)** is always rebuilt from each split's training days only.

**The weekly rolling (walk-forward) check.** Train on every week before the test week,
test on the next week, and repeat. Each round is exactly what "retrain every week as new data
comes in" would look like:

| Test round | Train on | Test on |
|---|---|---|
| 1 | Oct 14 – Nov 3 (3 weeks) | Nov 4 – 10 |
| 2 | Oct 14 – Nov 10 | Nov 11 – 17 |
| 3 | Oct 14 – Nov 17 | Nov 18 – 24 |
| 4 | Oct 14 – Nov 24 | Nov 25 – Dec 1 (Thanksgiving week) |
| **Shipped model** | **all 7 weeks** | — |

- Four honest scores show whether v2 beats v1 **every** week, not just once.
- Every test round is a full week, so every weekday and weekend block is tested.
- Thanksgiving week is its own round and is reported separately from normal weeks.
- At each boundary, training rows whose answer falls inside the test week are dropped (a 5:30 PM
  row asking about 45 minutes ahead would otherwise "see" 6:15 PM in the test week).

**Also considered on 2026-12-03:** a single 70/30 split by time (first ~34 days train, last ~15
test): honest, but only one score and half of the test is Thanksgiving week.

**Ruled out:** a random 70/30 split of rows (the leak above), a single "last 14 days" test (one
score, and it mixes Thanksgiving into it),
14-day rolling blocks (only two scores), and 14-day blocks with a random 70/30 inside each
(the leak above happens inside each block).

---

## D4: Docks, then bikes ✅

v2 predicts **free docks** at the drop-off dock only, like v1. The **% chance of a free dock** was
moved into v2 on 2026-12-02.

**Bikes at the pick-up dock (user, 2026-12-04): the same v5 pipeline on bike counts.** `dense_panel(...,
count="bikes")` fills the count from `bikes` and "usable" from `renting`; trees, error pool and % table are
unchanged. The rivals and v3-vs-trees were not re-run. On data Oct 14 - Dec 1 (109 trees), weekly check:

| Week starting | Bikes error | Brier | Minutes lost |
|---|---|---|---|
| Nov 4 | 0.887 | 0.0191 | 0.146 |
| Nov 11 | 0.757 | 0.0200 | 0.154 |
| Nov 18 | 0.874 | 0.0243 | 0.185 |
| Nov 25 (holiday) | 0.730 | 0.0180 | 0.137 |

Calibration (checked weeks, holidays out): in every 10-point band of the %, what happened is within
2.5 points of the average % said (e.g. said 24.5% -> 22.3%, said 75.5% -> 77.8%, said 99.5% -> 99.4%).
The app picks the start dock by expected time too: walk there + (1 - chance of a bike) x the detour to
the best other start, and shows the %, the 80% range and the backup.

**Near-ties (user, 2026-12-04).** Expected time alone suggested a 25% dock over a 100% one next to it to
save 6 seconds on average. Now options within **0.5 minutes** of the best expected time are tied; among
them the higher % (nearest 5%) wins, then the shorter walk (a rider on a bike wants to walk least).
Rejected: a 1-minute window (gives up more time), ties only within the same displayed minute (jumpy),
walk-only tie-break (keeps the 25% dock).

---

## D6: Three day types: Mon–Thu, Friday, Weekend ✅

**What we looked at:** the same activity measure as D1 (average docks changing per station per
hour), split by day of the week, with Thanksgiving Thursday and Friday left out so the holiday
doesn't distort the pattern:

```
hour   12a  3a  6a  7a  8a  9a  12p  3p  4p  5p  6p  7p  9p  11p
Mon    1.1 0.3 1.9 3.8 5.5 4.4  3.4 4.6 5.4 6.5 6.2 4.9 3.0  1.7
Tue    1.1 0.3 2.4 4.5 6.5 4.9  3.5 4.7 5.3 6.7 6.3 5.1 3.3  2.0
Wed    1.3 0.3 2.1 4.1 6.0 5.0  3.8 4.8 5.4 6.6 6.5 5.2 3.5  2.2
Thu    1.5 0.3 2.4 4.7 7.0 5.5  3.3 4.6 5.2 6.5 6.1 5.0 3.5  2.4
Fri    1.7 0.4 1.9 3.3 4.3 4.0  3.9 5.0 5.5 6.1 5.8 4.5 3.1  2.6
Sat    2.1 0.9 0.8 1.5 2.5 3.5  5.1 5.3 5.3 4.9 4.6 4.1 3.0  2.6
Sun    2.4 0.9 0.7 1.2 2.0 3.0  4.9 5.3 5.2 4.7 4.3 3.6 2.4  1.5
```

- **Monday to Thursday are almost identical:** strong 8 AM rush (5.5–7.0) and 5 PM rush.
- **Friday is a hybrid:** its morning rush is about a third weaker (4.3 at 8 AM), the evening
  rush is normal, and late night is busier, like a weekend (2.6 at 11 PM).
- **Saturday and Sunday are close:** no rush, a midday plateau, busy after midnight. Sunday night
  winds down earlier.

**Decided:** three day types: **Mon–Thu**, **Friday**, **Weekend**.

---

## D5: Time-of-day blocks (14 situations) ✅

| Day type | Blocks |
|---|---|
| **Mon–Thu** | 🌙 Overnight 12–6 AM · 🌅 Morning rush 6–10 AM · ☀️ Midday 10 AM–4 PM · 🌆 Evening rush 4–8 PM · 🌃 Evening 8 PM–12 AM |
| **Friday** | The same 5 blocks as Mon–Thu, with their own numbers |
| **Weekend** | 🌃 Late night 12–4 AM · 🌙 Early morning 4–9 AM · ☀️ Daytime 9 AM–7 PM · 🌆 Evening 7 PM–12 AM |

**5 + 5 + 4 = 14 situations.**

- **Friday shares the weekday hours** but gets its own numbers, so Friday's weaker morning rush and
  busier evening are learned without inventing new boundaries, and it compares directly with Mon–Thu.
- **The weekend night is split** because 12–2 AM is busy (2.1–2.4 docks/hour, people heading home)
  while 4–7 AM is the quietest time of the week (0.6–0.9).
- **Not chosen:** one group per hour (over 2,000 groups once areas are added, neighbouring hours
  learn the same thing) and a smooth time-of-day curve (one wave can't make two sharp rush peaks).
- **Block edges** (9:55 AM is "rush", 10:05 AM is "midday") are softened by the hourly station
  habit (D8).

---

## D7: Areas: 30 map clusters of nearby stations ✅

**Why not Citi Bike's own regions:** 2,382 of the 2,500 stations are in one region (all of NYC),
so they can't separate neighbourhoods.

**Decided:** group stations by location into **30 areas** with k-means clustering (fixed seed 42),
about 80 stations per area. Each area is a "where" group; combined with the 14 time situations
that makes **420 groups**.

![Model v2 areas](images/v2_areas_map.png)

- 38 to 150 stations per area (median 77). Jersey City and Hoboken form their own areas (3, 18).
- Even in the first test round (only 3 training weeks), the smallest group still has
  **5,302 training rows** (Friday rush hours in area 3); the median group has 27,589.

---

## D7b: Traffic-type groups, tested against areas ✅ (2026-12-03)

**The problem with areas:** one area can mix an office dock that fills up in the morning with a
residential dock next door that empties. Station habit (D8) already gives each station its own
*average* direction, but the groups decide **how much the other inputs count** (how far a
15-minute trend carries, how strongly a dock drifts toward the middle). Those effects likely
depend more on what kind of dock it is than on where it is on the map.

**Decided:** build a second grouping by **traffic shape** and compare it with the 30 areas.

- **How:** k-means on each station's habit pattern hour by hour for Mon–Thu, Friday and
  weekend, scaled so busy and quiet docks with the same *shape* land together.
- **How many:** about **6–10 traffic types**, chosen by how well the clusters separate, each
  nameable (for example "morning-filling office docks", "morning-emptying home docks",
  "weekend/park docks", "quiet docks"). With the 14 situations that is about 110 groups, each
  with more rows than the area groups.
- **No peeking:** the traffic types are learned from each split's training days only, like habit.
- **Comparison:** areas vs traffic types on the 70/30 day splits and the weekly check (D3);
  keep whichever has lower error and fewer minutes lost.

| Option considered | Why chosen / not |
|---|---|
| **Traffic shape** ✅ | Docks that behave alike share a formula; fixes the office-vs-home mix |
| Traffic volume tiers (busy/medium/quiet) | Puts docks that move in opposite directions in one group |
| Area × traffic type | Twice the complexity before knowing traffic grouping helps; try only if traffic types win and errors still show a pattern by location |
| Keep areas only | Stays if it wins the comparison |

**Result (v3 run, 2026-12-03): areas kept.** On the 10 day splits (rounded toward now), 10 traffic
types were 0.0007 docks better than the 30 areas (0.867 vs 0.868), with a 95% range of −0.0016 to
+0.0001 (not significant); 6, 8 and 10 types were within 0.0005 of each other. The types also
shifted between splits (adjusted Rand index about 0.5, where 1 = the same types every time), so a
station could change formula after each weekly retrain. The types themselves are meaningful (for
slides): about 230 "office" docks lose ~5 free docks an hour 7–10 AM and regain ~4 an hour
4–7 PM, about 250 "home" docks do the reverse, and about 450 are quiet. Station habit already
carries each station's own pattern, so grouping by traffic adds nothing over grouping by area.

---

## D8: Station habit, hourly, blended toward the area ✅

**What we looked at:** each station's average net change in free docks per hour on Mon–Thu
(positive = docks freeing up as bikes leave, negative = filling as bikes arrive):

```
hour                        12a   6a    7a    8a    9a   10a  12p   3p   4p    5p    6p   7p   9p
E 40 St & 5 Ave (Midtown)   0.7  -3.9 -10.0 -34.6 -25.1  0.0  1.3  2.2 13.9  32.7  16.7  5.9  3.7
W 106 St & Amsterdam (UWS) -0.1   2.4   4.9   7.3   0.9  1.1  0.3 -1.1 -1.7  -4.0  -4.3 -2.3 -1.9
```

The Midtown office dock loses about **35 free docks an hour at 8 AM** and frees up about 33 an
hour at 5 PM. The Upper West Side dock is the mirror image and much milder. Two stations in the
same part of the city can behave completely differently, and 7 AM differs from 8 AM even inside
one block.

**Decided:** each station's average change in free docks per minute for every **local hour ×
day type**, learned **only from each test round's training weeks**, blended toward its area's
average when it has little history:

> **habit = (station's days × station's average + 3 × area's average) ÷ (station's days + 3)**

| Station's training days for that hour and day type | Own habit | Area average |
|---|---|---|
| 0 (brand-new dock) | 0% | 100% |
| 3 | 50% | 50% |
| 12 (Mon–Thu, 3 weeks) | 80% | 20% |
| 24 (Mon–Thu, 6 weeks) | 89% | 11% |

- Busy stations keep their own pattern; Friday, weekends and new docks lean on their area.
- A station or hour with no data uses the area's average; with neither, the habit is 0
  (0.1% of rows).
- Whether to try other blend values (1 and 7 days) is decided with the scoring in D14.
- **With the day splits (D3, 2026-12-03):** the habit is learned from each split's *training
  days*, not from "everything before a cut-off date". Today's code (`compute_habits` in
  `model/v2_situation.py`) only supports a cut-off date (`train_end`), so it must take a set of
  training days instead.

---

## D9: Predict the future number of free docks directly ✅

Like v1, the regression learns **"free docks when you arrive"** directly (not the change from now).
Predictions are kept between 0 and the station's capacity.

---

## D10: Minutes until arrival, with interactions ✅

Minutes until arrival is an input, and the **trend**, **habit** and **docks now** each also enter
**multiplied by minutes**, so their effect grows with the length of the trip:

> docks at arrival = a + b·(docks now) + … + c·(minutes) + d·(minutes × trend) + e·(minutes × habit) + f·(minutes × docks now)

- **minutes × trend:** a dock losing bikes keeps losing them; the longer the trip, the more.
- **minutes × habit:** a station's usual pattern adds up over the minutes until you arrive.
- **minutes × docks now:** nearly-full and nearly-empty docks drift back toward the middle over time.

One formula covers every arrival time (13 or 37 minutes too). If long trips turn out biased in
Task 5, a curved time term (minutes²) is the planned fix.

---

## D11: An own formula for every group (420) ✅

Your "split first, then a regression in each group" idea: each of the **14 time situations × 30
areas = 420 groups** gets its own formula with its own numbers, so for example a falling trend
can count for a lot at Midtown morning rush and for little in Queens overnight.

- **Safety net:** a group whose inputs can't be told apart falls back to its situation's formula
  (one of 14), and the number of fallbacks is reported.
- **Comparison:** the 14-formula version (one per situation) is fitted alongside and compared on
  the weekly test rounds; the final choice is D15.

---

## D12: The inputs (12 numbers per formula) ✅

| Input | Why |
|---|---|
| Starting value | Every regression has one |
| Docks now | The starting point (v1's strongest input) |
| Capacity | Big stations swing more; v1 used it |
| 15-minute trend (docks now − 15 min ago) | v1's trend input |
| 5-minute trend (docks now − 5 min ago) | Catches sudden bursts (a train arriving) |
| Station habit (D8) | The station's own pattern for this hour and day type |
| Missing-history flag | "History unknown" isn't mistaken for "no change" |
| Minutes until arrival | D10 |
| Minutes × docks now, × 15-min trend, × 5-min trend, × habit | D10: effects grow with trip length |

Left out: **how full** (docks ÷ capacity), because it overlaps with docks now and capacity and
would make the numbers hard to read.

---

## C1: Inputs that never vary inside a group are skipped ✅

**What we found:** the missing-history flag is 1 in only **0.17%** of rows, and **270 of the 420
groups never contain one**. In those groups the flag is always 0, so the math can't learn a number
for it, and the first fit sent all 270 groups to the fallback.

**Decided:** inside a group, an input that never varies is **skipped** (its number is 0 for that
group) and the group keeps its own formula. A group only falls back when inputs that *do* vary
still can't be told apart. Result: **all 420 groups have their own formula, 0 fall back**; the
missing-history flag is skipped in 270 groups and used in the 150 where reopening docks occur.

---

## D13: numpy fits the model, statsmodels makes the tables ✅

All four tools considered (statsmodels, numpy, scikit-learn, or a mix) produce **the same
model**: they solve the same least-squares problem and give identical coefficients. The choice
is only about speed and extra statistics.

- **numpy** fits all 434 formulas (420 groups + 14 situations): about 30 seconds per full fit.
- **statsmodels** then refits chosen groups to print v1-style tables with standard errors and
  p-values for the slides. A test proves both give the same coefficients.

**First look** (10% sample, all 7 weeks): Midtown area 26, Mon–Thu morning rush (63,938 rows):

| Input | Number | p-value | Plain English |
|---|---|---|---|
| Docks now | 0.993 | <0.001 | Start from what's there now |
| Minutes × habit | 0.927 | <0.001 | The station's usual pattern counts almost fully, scaled by trip length |
| 15-minute trend | 0.195 | <0.001 | About 20% of the last 15 minutes' change carries straight through |
| Minutes × docks now | −0.0023 | <0.001 | Drift toward the middle: 40 free docks, 30 minutes out → about 2.8 fewer |
| Missing-history flag | −2.43 | <0.001 | Docks just reopening have about 2.4 fewer free docks than expected |
| 5-minute trend | −0.063 | 0.015 | Small once the 15-minute trend is known |
| Minutes × 5-minute trend | −0.0013 | 0.072 | Not clearly different from 0 here |

These are a first look; the honest scores against v1 come from the weekly test rounds in Task 5.

---

## D14a: Round predictions toward docks now ✅ (2026-12-03, v3)

The app shows whole docks. Rounding toward the current count (for example 6.6 predicted with 8
free now → 7; with 5 free now → 6) scored best of the rounding rules on the 10% sample, normal
weeks:

| | Avg docks off | Within 2 docks | Minutes lost |
|---|---|---|---|
| v2 unrounded | 0.914 | 87.4% | 0.398 |
| **v2 rounded toward now** | **0.832** | **91.1%** | **0.354** |
| Docks now | 0.874 | 90.8% | 0.362 |

With it, v2 beats "docks now" overall. The % chance (v5) still uses the **unrounded** prediction.

---

## R1: Retrain once a week after shipping ✅

After v2 ships, it's refit every week on all recordings so far. Where the job runs and what
happens if a week's model scores worse are decided in Task 9.

**Automated (user, 2026-12-04), for v5:**
- **Runs on** GitHub Actions in tandem-model (`.github/workflows/weekly-retrain.yml`), Wednesdays 10:00 UTC
  (weeks start on the first recorded day, a Wednesday, so the newest week is whole), or by hand.
  tandem-model is public, so the 16 GB runner is free. Data: a fresh copy of `alexxu2027/tandem-data`.
- **Rebuilds everything** (`model/retrain_weekly.py`): every whole New York day so far, the 10 day splits
  (their errors fill the % table), the trees on all days, the table, the parity rows.
- **Check:** ship only if the model and app tests pass and the newest week (trained on the weeks before it)
  is within 15% of the median of up to 6 earlier weekly rounds on docks error, Brier and minutes lost
  (go at a % of 8/11 or more). Holiday weeks are left out of the median. A failed check opens no pull request;
  the report and files stay on the run for 30 days.
- **Ships** as a pull request on Tandem-App with the week's report; merging deploys on Railway (keeps the
  user's approve-every-push rule). An older unmerged retrain pull request is closed when a new one opens.
- Needs the `TANDEM_APP_TOKEN` secret: a fine-grained token for Tandem-App with Contents and Pull requests
  read/write.
- Known gaps: only Thanksgiving is treated as a holiday (Christmas week may fail the check, which the
  report will show); tandem-model's own `model/output/app_v5/` is not updated by the job.

---

## S1: Sampling the starting moments ✅

**What it means:** every station has a snapshot every 5 minutes. Turning every snapshot into
12 training rows (one per arrival time) would make about 400 million rows, far too big for an
8.6 GB laptop, and snapshots 5 minutes apart are near-duplicates anyway. So we keep a subset of
"starting moments", and each kept moment gets all 12 arrival times.

**Changed (2026-12-03): train and score on all the data.** A regression doesn't need every row
in memory: least squares only needs running totals (X′X and X′y) per group. The data is read in
chunks and the totals are kept **per day**, so any training set (a 70/30 day split, a weekly
round, or the final model) is just a sum of daily totals and takes seconds. The slow pass over
all the data (estimated 10–20 minutes) runs once per set of inputs. Station habit changes with
every split, so the daily totals also keep the sums the habit terms need (per station, day type
and hour) and the habit parts are added once each split's habits are known. Same coefficients as
fitting everything at once. The 10% sample can still be used for quick experiments.

**Previously decided: every 15 minutes, a random 25% of moments, fixed seed 42** (about 33 million rows,
1.4 GB, about 1 minute to build). For quick experiments while comparing variants we use a
**10%** sample (about 13 million rows); the final model and every reported score use **25%**.

| Option considered | Rows | Why chosen / not |
|---|---|---|
| Every hour, all moments | 33M | Same size, but only starting moments on the hour |
| **Every 15 min, 25%** ✅ | **33M** | Same size, covers :00 / :15 / :30 / :45, still >100k rows per group |
| Every 15 min, 10% | 13M | Used for fast experiments only |

---

## v3 results (2026-12-03) ✅

`model/run_v3.py`, all **396 million rows** (every 5-minute starting moment, Oct 14 – Dec 1),
code in `model/v3.py`, tests in `tests/test_v3.py` (the running totals reproduce v2's coefficients,
predictions, habits and standard errors exactly). Tables and charts: `Visualizing_Models/v3_*`.
Final model (30 areas × 14 situations = 420 formulas, no fallbacks, smallest group 151,498 rows):
`model/output/v3_params.npz`.

**Main score: 10 day splits** (Thanksgiving Thu/Fri reported apart):

| | Avg docks off | Within 2 docks | Minutes lost |
|---|---|---|---|
| **v3 (30 areas, rounded toward now)** | **0.868** | **90.7%** | **0.384** |
| v3 unrounded | 0.932 | 87.0% | 0.422 |
| v2 setup (10% sample, rounded) | 0.870 | 90.6% | 0.384 |
| Docks now | 0.904 | 90.4% | 0.390 |
| v1 (as the app uses it) | 1.096 | 85.3% | 0.403 |

**Weekly check, normal weeks:** v3 0.830 docks off (minutes lost 0.356), docks now 0.872 (0.363),
v1 1.061 (0.376). v3 wins weeks 3, 4 and 5; docks now wins Thanksgiving week (0.621 vs 0.658).

**Is the improvement real? (bootstrap over 44 whole test days, 5,000 resamples)**

| v3 compared with | Difference in avg docks off | 95% range | Splits won (error / minutes lost) |
|---|---|---|---|
| v1 | −0.229 | −0.241 to −0.216 | 10/10 · 10/10 |
| Docks now | −0.036 | −0.052 to −0.021 | 9/10 · 10/10 |
| v2 setup (10% sample) | −0.0015 | −0.0027 to −0.0004 | 9/10 · 7/10 |

**What v3 taught us**
1. v3 beats v1 by a lot and is the **first version that clearly beats "docks now"**.
2. **Rounding toward now is the biggest single gain** (0.932 → 0.868). Unrounded, v3 loses to docks now.
3. **All data barely helps** (0.0015 docks over the 10% sample: real but tiny): snapshots 5 minutes
   apart are near-duplicates. The gain is no sample to defend and bigger groups.
4. **Traffic types tie with areas** (D7b above).
5. **The gain is in rush hours:** vs docks now, Mon–Thu morning rush 0.30 docks closer, evening
   rush 0.16; overnight and weekends tie or lose by up to 0.03.
6. **Short trips:** docks now is slightly better at 5 and 10 minutes (0.266 vs 0.281 at 5); v3
   wins from 20 minutes and by 0.10 at 60.
7. **Nearly all minutes lost come from tight docks** (3 or fewer free now): 1.46 per trip there vs
   0.03 elsewhere (v3 still best: docks now 1.49, v1 1.54). This is what v5's % chance is for.
8. **The day splits were not optimistic:** they scored harder than the weekly check (0.868 vs 0.830).
9. **Holidays break the patterns:** on Thanksgiving Thu/Fri docks now wins (0.37 vs 0.52).
10. **With 396M rows nearly every coefficient has p < 0.001**, so coefficient p-values can't tell
    inputs apart; the bootstrap of the improvement is the meaningful significance test.

---

## v4 plan: gradient boosted trees (decided 2026-12-03)

The user moved gradient boosted trees ahead of the simulation. v4 is a GBT model that predicts the
same thing as v3 (free docks at arrival) and is scored on the **same 10 day splits + weekly check**,
so the two can be compared directly. Why: v3's straight lines struggle with the full/empty walls
(rounding toward now is v3's biggest gain), with inputs that change each other's effect, and with
tight docks, where almost all minutes are lost. Trees handle these on their own.
Known costs: it needs a sample instead of running totals (all data only helped v3 by 0.0015),
it's explained with feature importance / SHAP instead of coefficients, and the app needs a model file.
The v4 details (inputs, sample size, tuning, rounding, what counts as a win) were decided for a first test (below).

**v4 test setup (decided 2026-12-03):** LightGBM on v3's raw inputs (docks now, capacity, 15/5-minute
trends, missing flag, habit, minutes until arrival, time of day, day type), predicting the **change from
docks now**, standard settings + early stopping on 15% of the training days. Rows: v3's 10% sample
(13.2M rows); v3 and the trees are scored on the **identical test rows** of the 10 day splits + weekly
check. Bar (user): keep the trees only if they beat v3 and the bootstrap 95% range is below 0, else scrap.
Code: `model/v4_gbt.py`, `model/run_v4_gbt.py`, tests in `tests/test_v4_gbt.py`;
results in `model/output/v4_gbt_summary.json`.

**Results (2026-12-03, after fixing early stopping):** the first run let early stopping hold out
Thanksgiving week, whose unusual days stopped two splits after 7 and 16 trees (those were the only two
splits the trees lost; first run: −0.0054 docks, saved in `model/cache/v4/first_run/`). Thanksgiving week
is now never held out (it still trains the trees); every split uses 72–199 trees.

| 10 day splits (Thanksgiving Thu/Fri apart) | Avg docks off | Within 2 | Minutes lost | RMSE |
|---|---|---|---|---|
| Trees, rounded toward now | **0.856** | **90.9%** | 0.3846 | **1.871** |
| v3, rounded toward now | 0.865 | 90.7% | **0.3841** | 1.894 |
| Docks now | 0.899 | 90.4% | 0.3903 | 2.084 |

- Trees minus v3: **−0.0088 docks** (95% range −0.0109 to −0.0068): **passes the bar**. Trees win
  **10 of 10** splits on error, but **lose 10 of 10 on minutes lost** (by about 0.0005 minutes per trip).
- The gain grows with trip length: about even at 5 minutes, 1.268 vs 1.288 at 60 minutes.
- Weekly check, normal weeks: trees 0.820 vs v3 0.827; minutes lost 0.3560 vs 0.3557.
- Tight docks (3 or fewer free): trees 0.538 vs v3 0.544 docks off; minutes lost 1.466 vs 1.463.
- Thanksgiving Thu/Fri: trees 0.512, v3 0.534, docks now still best at 0.373.
- What the trees use (share of gain): habit 57%, minutes until arrival 14%, docks now 13%, capacity 5%,
  time of day 5%, trends 6%, day type 0.5%.
- Why error improves but minutes lost doesn't: minutes lost depends only on which side of "3 docks" the
  prediction falls (go or reroute), and the trees were trained to get the count close, not to get that
  call right. v5's % chance and cutoff replace that rule.

**Decided (2026-12-03): carry both into v5.** The trees passed the bar on count error, but the question
that matters (better go/reroute calls) is answered by v5's % chance. v5 builds an error pool for **both**
v3 and the trees and ships whichever scores better on its scores (Brier, calibration, minutes lost with
the chosen cutoff, tight docks).

---|---|---|---|
| Trees, rounded toward now | **0.859** | 90.8% | 0.385 |
| v3, rounded toward now | 0.865 | 90.7% | **0.384** |
| Docks now | 0.899 | 90.4% | 0.390 |

- Trees minus v3: **−0.0054 docks** (95% range −0.0078 to −0.0031), so it passes the bar on paper. The trees
  win 8 of 10 splits on error but **lose 9 of 10 on minutes lost** (by about 0.001 minutes).
- Weekly check, normal weeks: trees 0.820 vs v3 0.827; minutes lost tie (0.3560 vs 0.3557).
- Tight docks (3 or fewer free): trees 0.540 vs v3 0.544 docks off; minutes lost 1.468 vs 1.463.
- Habit does 59% of the trees' work, then minutes until arrival (14%) and docks now (13%).
- **Flaw found:** the two splits the trees lost (5 and 8) are the ones where early stopping quit after
  7 and 16 trees (others: 70–165). Split 5's held-out days included Thanksgiving, and split 8's included
  the day before it. So the trees in those splits were barely trained.

---

## v5 plan: the simulation (decided 2026-12-03, was v4)

The simulation moved from v4 to v5. It is built on **both** count models, v3 and the v4 trees (decided
2026-12-03), and v5's scores pick which one ships. Where the table below says "v3", read it as "each
count model".

v5 turns v3's count into a **% chance of an open dock and a range**, then uses them to decide
(simulation feeding an optimization). Choices made by the user, factor by factor:

| # | Factor | Choice |
|---|---|---|
| 1 | Simulation method | **D: build both A (re-use v3's real errors) and C (v3 center + Poisson spread, Skellam formula) and compare.** It's a one-off test, so the extra time is fine; ship whichever scores better. C needs Citi Bike's monthly trip files (bikes in and out per station and hour), which are not downloaded yet. |
| 2 | Number of runs | **D: exact calculation for the app (every error in the bucket, no random wobble) plus a 1,000-draw Monte Carlo demo showing they agree** |
| 3 | Errors measured from | **A: v3's unrounded prediction** |
| 4 | Where errors come from | **A: out-of-sample errors from the 10 day splits** (~115M) |
| 5 | Keeping the test honest | **B: when scoring a day, leave that day's whole week out of the error pool** (neighbouring days share weather and events) |
| 6 | Holidays in the pool | **B: exclude Thanksgiving Thu/Fri** (holidays handled later with the holiday flag) |
| 7 | Recency | **A: all weeks equal, and test B (recent weeks weighted more) as a variant; keep the better one** |
| 8 | Bucket | **C: situation × trip length × docks-now band × station busyness tier** (quiet / medium / busy) |
| 9 | Docks-now bands | **B: 0, 1–2, 3–5, 6–10, 11+** |
| 10 | Trip lengths in between | **B: blend the two neighbouring trained lengths** (13 min = mix of 10 and 15) |
| 11 | Minimum bucket size | **A: at least 1,000 errors, else merge into the broader bucket** (drop busyness, then the band) |
| 12 | How errors are applied | **A: added as-is** |
| 13 | Full / empty limits | **A: keep each result between 0 and capacity** |
| 14 | "Open dock" means | **A: at least 1 free dock** |
| 15 | Range shown | **A: 80% range (10th–90th percentile)** |
| 16 | Calibration fix | **B: isotonic recalibration on a held-out week, only if the calibration chart shows it's off** |
| 17 | Compared against | **C: logistic, recalibrated logistic, and "free now = 100%, full now = 0%"** |
| 18 | Scores | **C: Brier, calibration chart, range coverage and width, minutes lost, tight docks separately** |
| 19 | Test design | **A: the same 10 day splits + weekly check as v3** |
| 20 | How the app gets the % | **A: precomputed lookup table per bucket, rebuilt at each weekly retrain** |
| 21 | How the % is shown | **Nearest 5%, no word** ("85%"; changed 2026-12-04, was D: plus a word) |
| 22 | Go/reroute rule (the optimization) | **C: now, reroute below a % cutoff chosen to minimize minutes lost; later, lowest expected trip time** |
| 23 | Minutes-lost costs | **B: keep 8 and 3, and show the chosen cutoff holds when they vary** (e.g. 5–12 and 2–5) |

---

## v5 results, method A (2026-12-03)

**Choices for this run (2026-12-03):** error pools and scoring on v3's 10% sample for both count models
(35.7M out-of-sample errors per model); busyness tiers = thirds of stations by average docks changing per
hour on each split's training days; method A first, method C after the trip files are downloaded;
logistic rival = v2's logistic (per situation: count, minutes, count x minutes, capacity) fed each count.
"Open" = the simulated count rounds to at least 1 (prediction + error >= 0.5). Every row got its full
bucket (no merging needed). Code: `model/v5_sim.py`, `model/run_v5.py`, tests in `tests/test_v5_sim.py`;
results in `model/output/v5_summary.json`, `Visualizing_Models/v5_day_splits.csv` and `v5_calibration.csv`.

| 10 day splits, normal days | Brier (lower = better) | Minutes lost | Tight docks: Brier | Tight: minutes lost |
|---|---|---|---|---|
| **Simulation on trees** | **0.0281** | 0.2098 | **0.1040** | 0.766 |
| Simulation on v3 | 0.0284 | 0.2094 | 0.1051 | 0.763 |
| Recalibrated logistic on v3 | 0.0303 | 0.2058 | 0.1122 | 0.750 |
| Logistic on v3 | 0.0317 | 0.2060 | 0.1180 | 0.750 |
| **Free now = 100%, full now = 0%** | 0.0375 | **0.2057** | 0.1409 | **0.748** |
| Today's rule (v3 count >= 3) | 0.1206 | 0.3840 | 0.4739 | 1.463 |

- **Best % chance: the simulation on the trees.** It beats the simulation on v3 on Brier in 10 of 10 splits
  (−0.00033, 95% range −0.00050 to −0.00018) and both logistic rivals. It is also the best calibrated: every
  10-point band is within 2 points of what happened. The simulation on v3 is a little too cautious from 30
  to 60% (says 36%, 42% were open), so isotonic recalibration (factor 16) would only matter for v3.
- **80% range:** covers 80.1% (v3) / 80.1% (trees) of answers, about 2.8 docks wide on average.
- **Minutes lost: the big gain is from changing the rule, not from the simulation.** Going when the chance is
  at least about 73% (the cutoff chosen on other weeks: 0.72–0.74 every week, matching 8 / (8 + 3) = 0.727)
  cuts minutes lost from 0.384 to 0.209, −0.175 (95% range −0.179 to −0.170). But **"go if any dock is free
  now" does as well (0.206)**, and in the weekly check it is best (0.176 vs 0.186). Today's rule (reroute
  when fewer than 3 are predicted) sends riders away from docks that would have had room.
- **Why:** 92% of rows have a chance above 90%, and over most trips a dock that has room now still has
  room on arrival. The % is most useful as information shown to the rider; for the go/reroute call it
  doesn't yet beat the simple rule.
- **The cutoff moves with the costs** (factor 23): 0.43 to 0.88 across full-dock costs of 5–12 and detour
  costs of 2–5 minutes, so the costs need defending.
- Thanksgiving Thu/Fri: free-now has the best Brier (0.014), then the simulation on trees (0.016).
**By trip length (2026-12-03):** minutes lost per trip, cutoffs chosen on the other weeks for each trip
length (`model/output/v5_by_trip_length.json`, `Visualizing_Models/v5_minutes_lost_by_trip_length.csv`):

| Minutes until arrival | 5 | 10 | 20 | 30 | 45 | 60 |
|---|---|---|---|---|---|---|
| Free now = 100%, full now = 0% | **0.079** | 0.121 | 0.175 | 0.210 | **0.252** | **0.283** |
| Simulation on trees | 0.081 | **0.120** | 0.175 | 0.216 | 0.259 | 0.289 |
| Simulation on v3 | 0.083 | 0.123 | 0.176 | 0.214 | 0.256 | 0.288 |
| Recalibrated logistic on v3 | 0.080 | 0.121 | 0.174 | **0.209** | 0.253 | 0.286 |
| Today's rule (v3 count >= 3) | 0.350 | 0.359 | 0.372 | 0.384 | 0.398 | 0.408 |

- **"Free now" ties or wins at every trip length, long trips included.** The simulation is only ahead at
  10–15 minutes, by about 0.001. Picking the better rule per trip length (simulation on trees or free
  now, chosen on the other weeks) gives 0.2058, the same as free now alone (0.2057).
- A separate cutoff per trip length doesn't help either: the best cutoffs are 0.70–0.75 at every length.
- So under the 8 / 3 minute costs, the % chance **does not improve the go/reroute call** over "go if any
  dock is free now". Its value is the information shown to the rider, and later (factor 22's second step)
  comparing nearby docks by expected trip time.

- Not done yet: recency weighting (factor 7, variant B), method C, and the lookup table for the app.

---

## v5 step 2: choosing the drop-off dock by expected time (first replay, 2026-12-03)

**The user's idea:** compare docks by expected trip time, so a dock 1 minute further that's surely open can beat
a closer one that may be full: expected time = ride + walk + (1 − chance open) × extra time if full.
**Choices (user):** extra time if full = ride on to the best other candidate + change in walking + that dock's
own risk × 3 minutes; candidates = the 3 docks nearest the destination; travel times from Tandem-App's formula
(straight line × 1.3, bike 230 m/min, walk 80 m/min) checked against Google; riders from Citi Bike's October
trips; rivals: always the nearest dock, the nearest with a free space now, the highest %.
Code: `model/v5_docks.py`, `model/run_v5_docks.py`, tests `tests/test_v5_docks.py`; results
`model/output/v5_docks_summary.json`, `v5_google_check.json`, `Visualizing_Models/v5_docks_replay.csv`.

**Replay:** 171,489 real trips (Oct 14–31, random 200,000, those with every dock's data), destination = the
trip's end dock, out-of-sample chances (models from a day split holding the day out, pool without its week).

| Strategy | Minutes per trip | First choice full | Picks the nearest |
|---|---|---|---|
| Expected time, trees' % | 11.599 | 4.1% | 96.8% |
| Always the nearest dock | 11.599 | 4.1% | 100% |
| Expected time, v3's % | 11.604 | 4.1% | 96.4% |
| Nearest with a free space now | 11.645 | 3.1% | 96.1% |
| Highest % (trees), ignoring time | 13.364 | 2.1% | 46.6% |

- Expected time **ties "always the nearest"** (−0.0002 min, 95% range −0.003 to +0.003). Even picking the best
  strategy for each trip in hindsight only reaches 11.53, so there is at most 0.07 min per trip to win.
- Why: only 4% of first choices are full, and a full dock's backup is usually a 1–2 minute ride away, while
  the 2nd and 3rd nearest docks are a 3–4 minute walk from the destination. Skipping the nearest dock rarely pays.
- "Free now" and "highest %" are worse: they send riders to further docks that didn't need avoiding.
- **Google check (3,000 lookups, inside the free monthly allowance):** Google's times are 8% (bike) and 9% (walk)
  longer than the formula at the median; walks are within 1 minute 87% of the time, rides only 33% (mean gap
  2.3 min). Rerunning with times scaled by Google's medians gives the same result (expected time − nearest
  = +0.001, 95% range −0.002 to +0.005).
- **Flaw:** the destination is where each rider actually docked, so the nearest candidate is a dock that
  really had room for that rider. That favours "always the nearest". Needs a rerun with destinations not tied
  to where riders docked.

**Rerun with random destinations (2026-12-03):** each destination is a random point within 400 m of the
trip's end dock (uniform over the disc); candidates = the 3 docks nearest that point. 169,839 trips
(`model/output/v5_docks_summary_jitter.json`, `Visualizing_Models/v5_docks_replay_jitter.csv`).

| Strategy | Minutes per trip | First choice full | Tight docks*: minutes | Tight: first choice full |
|---|---|---|---|---|
| **Expected time, trees' %** | **13.491** | 5.4% | **14.568** | 22.4% |
| Expected time, v3's % | 13.493 | 5.3% | 14.576 | 22.0% |
| Fastest if open (ride + walk, no %) | 13.542 | 7.4% | 14.797 | 31.0% |
| Nearest dock with a free space now | 13.683 | 4.1% | 14.893 | 18.2% |
| Always the nearest dock | 13.714 | 7.4% | 15.048 | 34.3% |
| Highest % (trees), ignoring time | 14.443 | 2.3% | 15.623 | 10.5% |

\*Tight: 3 or fewer free docks at the dock nearest the destination when the rider leaves (20% of trips).

- **Expected time with the trees' % wins**, 95% ranges from bootstrapping the 17 days: −0.223 min vs always the
  nearest (−0.227 to −0.219), −0.191 vs the nearest free now, **−0.050 vs fastest if open (−0.053 to −0.047)**,
  −0.002 vs the same with v3's % (−0.003 to −0.001).
- Most of the gain over "nearest" (0.17 of 0.22 min) comes from weighing ride + walk time together. **The %
  adds 0.05 min (3 seconds) per trip on top**, and 0.23 min on tight trips, where first-choice-full drops from
  31% to 22%. Picking the best strategy per trip in hindsight reaches 13.43, so expected time gets about half
  of what was left over fastest-if-open.
- The first replay's tie came from its bias: the end dock was always where the rider found room.

**Decision (user, 2026-12-03): adopt expected time with the trees' % as v5's dock chooser.** ✅
- Why: best on every measure (average, tight trips, first-choice-full), and the trees also lead on Brier and
  calibration, so the trees are the count model that ships.
- Accepted costs: the % adds only ~3 seconds on an average trip (most of the gain is weighing ride + walk), and
  the app needs LightGBM, the % lookup and travel times for 3 candidate docks per ride.
- Fallbacks if shipping the trees proves hard: the same formula with v3's % (−0.002 min behind), or
  fastest-if-open (no model, ~3/4 of the gain).

## v5 step 3: the app (2026-12-03)

**Choices (user):** the app runs LightGBM itself; the shipped trees are fitted on all 49 days with a fixed
143 trees (the median the 10 day splits stopped at); the table holds the % per bucket at predicted counts
0 to 20 in steps of 0.05, plus the 10th/90th error for the 80% range; expected time picks the end dock
and drives mid-ride reroutes.

- Export: `model/export_v5_app.py` writes `trees.txt`, `tables.npz` (station habit, busyness tier,
  % table, ranges), `meta.json`, `check.json` to `model/output/app_v5/`, copied to
  `Tandem-App/app/model_v5/` (2.8 MB). The table comes from every day split's out-of-sample errors
  (35.7M, Thanksgiving Thu/Fri out); all 2,520 cells had 1,000+ errors, so none were merged.
- App: `app/model_v5.py` (inputs from the live feed, trees, lookup, blend between trip lengths) and
  `app/planner.py` (expected time over the 3 docks nearest the destination). A parity test checks 300
  exported rows give the same prediction and % in the app. Live smoke test: 2,476 of 2,477 reporting
  stations are in the export.
- **% shown as the number only (user, 2026-12-04):** "85% chance of room", to the nearest 5%, no word
  (changes factor 21, which was "nearest 5% plus a word").
- Kept as built: warn the rider when every candidate is under 50%; 2 start docks
  shortlisted for Google (~11 elements a trip, was ~15); reroute when another dock saves 0.5+ minutes,
  or saves anything while the rider's dock is under 50% (the margin alone kept riders heading to a 0%
  dock when a sure one was next door); stations newer than the export get no habit and the middle tier.
- Not done: the Docker image wasn't built locally (no Docker here); `/api/check` still uses model v1;
  rebuilding at each weekly retrain (factor 20) is a manual rerun of the export for now.

---

## Ideas noted along the way (not model v2)

| Idea | Where it belongs | Why |
|---|---|---|
| **"Just walk" option.** If walking the whole way is about as fast as walk → bike → walk (for example 6 minutes on foot vs 2 + 3 + 2), suggest walking instead. 21% of rides are under 5 minutes, so this comes up a lot. | The app's trip planner (v3) | It's a routing choice, not a dock prediction: the planner compares Google's walking time against the bike trip's total. Today the planner always plans walk → bike → walk. |
| **Bikes at the pick-up dock** | After v5 | Decided at D4. |
| **Weather (rain, temperature) and a holiday flag as inputs** | A later version (after v5) | Decided 2026-12-03. Needs historical weather to train on and a forecast at ride time; 7 weeks of data has few rainy days and one holiday, so more history is needed. |
| **Expected trip time** | Model v3 | Decided when v2 was scoped to the count model. (The % chance of a free dock moved into v2 on 2026-12-02.) |
