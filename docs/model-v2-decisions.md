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
| D5–D16 | Time groups, day types, areas, habit, model form, features, scoring, shipping | ⏳ Later tasks |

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

That's **8 situations** in total. (The exact block boundaries are confirmed in D5.)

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
