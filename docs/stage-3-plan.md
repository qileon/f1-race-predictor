# Stage 3 Plan: Qualifying Pace and the Driver/Car Split

**Goal:** Use the qualifying lap times, which the data source already provides, to measure how fast each car and each driver is in real units (percent of a lap behind the pole sitter), and split that pace into a car part and a driver part with a hierarchical Bayesian model. The result is a table like "team X is 0.4% off the pace this season" with uncertainty, plus a driver skill ranking that does not depend on which car the driver had.

**Why this before the race simulation:** Finishing positions only say who was ahead. Lap times say by how much, which is a much better signal. It is also what makes the car/driver split possible: two drivers in the same car at the same weekend differ only by driver skill.

## Global constraints

Everything in the Global Constraints of [implementation-plan.md](implementation-plan.md) and [stage-2-plan.md](stage-2-plan.md) still applies, in particular:

- A feature only uses what is known before the race. The qualifying time is known once qualifying is over, so it is a pre-race column.
- Features are `NaN` when undefined, never `0`.
- Settings of the learned models are fixed in advance, not tuned on the test seasons.
- Results are reported as measured, including when the new features do not help.

## Tasks

### Task 17: Qualifying times in the race table

Add the pre-race column `qualifying_time` (seconds, the driver's best time over Q1, Q2 and Q3; `NA` if he set none). `build_race_table` reads `Q1`, `Q2`, `Q3` from the qualifying data that is already cached, so nothing is downloaded. Rebuild the table from the cache.

### Task 18: `pace` feature group

Features from the qualifying times, with the gap to the pole sitter as a percentage of the pole time:

| Column | Meaning |
|---|---|
| `quali_gap_pct` | the driver's gap to pole in this race |
| `team_quali_gap_pct` | the gap of the team's quickest car in this race |
| `driver_quali_gap_5` | the driver's mean gap over his last 5 qualifyings |
| `team_quali_gap_5` | the team's mean gap (quickest car per weekend) over its last 5 weekends |

Add the group to the ablation in `run_models.py` as a sixth row and report it as measured.

### Task 19: Driver and car skill model

A hierarchical model of the qualifying gap, fitted with NumPyro:

- Each driver in each race has a gap `y`, with a heavy-tailed likelihood (a Student-t) so that crashes, red flags and Q1 exits do not distort the fit.
- `y = car[team, race] + skill[driver, season] + noise`.
- The car level of a team in a race varies around its season level, and the season level follows the previous season's with extra freedom at the 2022 and 2026 regulation changes.
- A driver's skill follows a random walk over seasons, so careers can rise and fall.
- Teammates share the car term in a race, which is what identifies the driver term.

Tests simulate data with known car and driver effects and check that the fit recovers them. The real fit writes `docs/skill-results.md` with the car pace of every team in every season, the latest car ranking, and the driver skill ranking with credible intervals, as tables.

## Out of scope for this stage

Race simulation and probabilities (Stage 4), race pace from lap times, plots and any visual presentation (to be decided together before they are built).

## Done when

The race table has qualifying times, the `pace` group is part of the ablation with an honest reading, the skill model passes the recovery tests and is fitted on all seasons, and `docs/skill-results.md` is committed.
