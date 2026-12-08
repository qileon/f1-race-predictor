# What worked and what did not

The question was: given everything known before a race, how well can each driver's result be predicted, and how sure can one be? These are the answers after testing on 2018-2026. Every forecast uses only what was known before it was made.

## The short version

- **The starting grid is very hard to beat.** As a list of names, the forecast picks the winner exactly as often as the grid does: 54% of races.
- **What the model adds is probabilities.** "The pole sitter wins" says nothing about how sure that is. The model gives every driver a chance of a win, a podium and points, and those chances are closer to what happens than the historical rate of each grid slot.
- **Practice helps the qualifying forecast,** by a small but measurable amount.
- **The car matters more than the driver,** by a factor that changes a lot between rule eras.

## Picking names

| Per race, 196 races | Forecast | Grid order |
|---|---|---|
| Winner picked | 54% | 54% |
| Podium places right (of 3) | 1.99 | 2.04 |
| Top 10 places right | 7.76 | 7.63 |

The model is about level with the grid: a little worse on the podium, a little better on the points places. It swings between seasons, from 86% of winners in 2023 to 36% in 2022, and in 2025 and 2026 the grid picked clearly more winners than the model. Per-season numbers are in [review-results.md](review-results.md).

## Probabilities

Log loss on 195 races, lower is better (the full report, with Brier scores and reliability tables, is in [probability-results.md](probability-results.md)):

| Forecast | Win | Podium | Top 10 |
|---|---|---|---|
| Everyone equally likely | 0.197 | 0.420 | 0.693 |
| How often each grid slot won before | 0.113 | 0.232 | 0.512 |
| The model | 0.109 | 0.217 | 0.502 |

- The gain over the grid slot rates is clear for the podium and small for the win. On the Brier score the model is not ahead for the win, and in 2025 and 2026 it was behind on log loss too.
- The chances are roughly honest: drivers given 20 to 35% to win did so 31% of the time. Around 35 to 50% the model is too careful, since those drivers won 57% of the time.

## What breaks a forecast

A quarter of all drivers finish five or more places away from where the model ranked them (2023 on):

- **When a driver finishes far lower than expected,** they retired in two cases of three. The model has no way to foresee a particular failure or crash.
- **When a driver finishes far higher than expected,** there is usually nothing on record (83%). This is mostly the mirror image of other people's trouble, plus strategy, tyre wear and race pace, none of which the model sees.

The website shows this for every race.

## Things that did not work

- **A model for each driver.** Far worse than one shared model: no driver has enough races of their own.
- **Piling on features.** Form, track history and career features improved the ordering of the whole field only a little (Spearman +0.02 over the grid), and the ranking model got worse than the grid at the winner. Qualifying lap time gaps added nothing to it. See [model-results.md](model-results.md).
- **One noise level for the whole order.** The first probability model was too timid at the front. Letting it learn that the front of a race follows the strengths closely while the back is nearly random fixed that.

## Qualifying and practice

Adding the practice laps of the weekend lowered the log loss of the qualifying forecast on 46 races of 2025 and 2026 (mean change -0.012 per race, 90% interval -0.016 to -0.008). Practice laps hide fuel loads and programmes, so the gain is modest. Details in [qualifying-results.md](qualifying-results.md).

## Car or driver?

A Bayesian model of qualifying laps splits each gap into a car part and a driver part. The cars differ more than the drivers in every season: about 5 times more in 2014, only 1.2 times more in 2023, and 4 times more in 2026, the first year of new rules. Details in [skill-results.md](skill-results.md).

## Limits

- The feature groups were compared on the test seasons themselves, so the best of them probably looks a little better than it will on new races.
- Retirements, weather, strategy and tyre wear are not modelled.
- Nine seasons are fewer than 200 races. Differences of a few percent in winners picked are noise.
- The pace split between car and driver is about one qualifying lap, not about race pace.
