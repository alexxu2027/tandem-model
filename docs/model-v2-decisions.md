# Model v2: decisions

Model v2 is an updated version of the group's v1 regression. It still predicts **how many free
docks a station will have**, but now for the rider's **actual arrival time** (not always
30 minutes), at **any time of day**, using more specific information about **when** and **where**.

Each decision below records what we chose, why, and what we looked at to decide.

| # | Decision | Status |
|---|---|---|
| D1 | Which hours and days to train on | ✅ Decided |
| D2 | Which arrival times to train on | ✅ Decided |
| D3 | How to split training and test data | ✅ Decided |
| D4 | Docks only, or docks and bikes | ✅ Decided |
| S1 | How many starting moments become training rows | ✅ Decided |
| D5 | Time-of-day blocks | ✅ Decided |
| D6 | Day types | ✅ Decided |
| D7 | Areas | ✅ Decided |
| D8 | Station habit | ✅ Decided |
| D9 | What the regression predicts | ✅ Decided |
| D10 | How arrival time enters | ✅ Decided |
| D11 | How the groups enter | ✅ Decided |
| D12 | Which inputs | ✅ Decided |
| C1 | Inputs that never vary inside a group | ✅ Decided |
| D13 | Fitting tool | ✅ Decided |
| R1 | Weekly retraining after shipping | ✅ Decided (Task 9) |
| D14–D16 | Scoring, which version to ship, how the app decides | ⏳ Later tasks |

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

## D3: How to split training and test data 🟡

**Why not a random split:** neighbouring rows share the same answer. A training row at 5:00 PM
asking about 35 minutes ahead and a test row at 5:05 PM asking about 30 minutes ahead are both
asking "how many docks at **5:35 PM**?" A random split puts rows like these on both sides, so the
test partly checks answers the model already saw. The score looks better than the model really
is. Splitting by time stops this: everything tested happens after everything trained on.

**Decided: a weekly rolling (walk-forward) test.** Train on every week before the test week,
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

**Ruled out:** a single "last 14 days" test (one score, and it mixes Thanksgiving into it),
14-day rolling blocks (only two scores), and 14-day blocks with a random 70/30 inside each
(the leak above happens inside each block).

---

## D4: Docks only ✅

v2 predicts **free docks** at the drop-off dock only, like v1.
**Bikes at the pick-up dock are planned for v3**, together with the chance model
("% chance of a free dock") and expected trip time.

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

## R1: Retrain once a week after shipping ✅

After v2 ships, it's refit every week on all recordings so far. Where the job runs and what
happens if a week's model scores worse are decided in Task 9.

---

## S1: Sampling the starting moments ✅

**What it means:** every station has a snapshot every 5 minutes. Turning every snapshot into
12 training rows (one per arrival time) would make about 400 million rows, far too big for an
8.6 GB laptop, and snapshots 5 minutes apart are near-duplicates anyway. So we keep a subset of
"starting moments", and each kept moment gets all 12 arrival times.

**Decided: every 15 minutes, a random 25% of moments, fixed seed 42** (about 33 million rows,
1.4 GB, about 1 minute to build). For quick experiments while comparing variants we use a
**10%** sample (about 13 million rows); the final model and every reported score use **25%**.

| Option considered | Rows | Why chosen / not |
|---|---|---|
| Every hour, all moments | 33M | Same size, but only starting moments on the hour |
| **Every 15 min, 25%** ✅ | **33M** | Same size, covers :00 / :15 / :30 / :45, still >100k rows per group |
| Every 15 min, 10% | 13M | Used for fast experiments only |

---

## Ideas noted along the way (not model v2)

| Idea | Where it belongs | Why |
|---|---|---|
| **"Just walk" option.** If walking the whole way is about as fast as walk → bike → walk (for example 6 minutes on foot vs 2 + 3 + 2), suggest walking instead. 21% of rides are under 5 minutes, so this comes up a lot. | The app's trip planner (v3) | It's a routing choice, not a dock prediction: the planner compares Google's walking time against the bike trip's total. Today the planner always plans walk → bike → walk. |
| **Bikes at the pick-up dock** | Model v3 | Decided at D4. |
| **% chance of a free dock and expected trip time** | Model v3 | Decided when v2 was scoped to the count model. |
