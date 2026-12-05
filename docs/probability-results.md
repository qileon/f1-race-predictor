# Race probabilities

For every driver and race the model gives the chance to win, to finish on the podium and to finish in the top 10. They come from simulating the race many times from a Plackett-Luce model fitted on the earlier races only (see `src/f1predictor/models/probability.py` and [stage-4-plan.md](stage-4-plan.md)). Every forecast is scored as a yes/no question on 195 races from 2018-2026.

Lower is better in the first two tables. Forecasts are clipped to between 0.1% and 99.9% for the log loss, for every model alike. The ridge penalty and the number of places with their own sharpness were chosen on the 2016 and 2017 seasons, before the test seasons.

## Log loss

| Model | Win | Podium | Top 10 |
|---|---|---|---|
| Everyone equally likely | 0.1969 | 0.4198 | 0.6926 |
| Grid slot rates | 0.1128 | 0.2317 | 0.5121 |
| Plackett-Luce, grid only | 0.1157 | 0.2362 | 0.5257 |
| Plackett-Luce, + qualifying pace | 0.1139 | 0.2218 | 0.5032 |
| Plackett-Luce, all features | 0.1091 | 0.2172 | 0.5019 |

## Brier score

| Model | Win | Podium | Top 10 |
|---|---|---|---|
| Everyone equally likely | 0.0470 | 0.1264 | 0.2497 |
| Grid slot rates | 0.0321 | 0.0684 | 0.1676 |
| Plackett-Luce, grid only | 0.0328 | 0.0694 | 0.1695 |
| Plackett-Luce, + qualifying pace | 0.0337 | 0.0679 | 0.1612 |
| Plackett-Luce, all features | 0.0324 | 0.0673 | 0.1593 |

## Chance given to the driver who then won

The average win probability the model gave to the actual winner. Higher is better; a field of 20 equally likely drivers would give 5%.

| Model | Average chance |
|---|---|
| Everyone equally likely | 5.0% |
| Grid slot rates | 34.5% |
| Plackett-Luce, grid only | 29.9% |
| Plackett-Luce, + qualifying pace | 27.1% |
| Plackett-Luce, all features | 30.1% |

## Reliability of Plackett-Luce, all features

When the model says a driver has a chance in the given range, how often did it happen? A well-calibrated model has the last two columns close to each other.

### Win

| Forecast | Cases | Mean forecast | Happened |
|---|---|---|---|
| 0% to 2% | 2732 | 0.2% | 0.1% |
| 2% to 5% | 318 | 3.3% | 0.9% |
| 5% to 10% | 239 | 7.2% | 4.2% |
| 10% to 20% | 298 | 14.5% | 10.1% |
| 20% to 35% | 215 | 26.6% | 31.2% |
| 35% to 50% | 124 | 41.2% | 57.3% |
| 50% to 70% | 15 | 54.3% | 60.0% |
| 70% to 100% | 1 | 75.6% | 100.0% |

### Podium

| Forecast | Cases | Mean forecast | Happened |
|---|---|---|---|
| 0% to 2% | 1963 | 0.6% | 0.4% |
| 2% to 5% | 483 | 3.2% | 3.3% |
| 5% to 10% | 248 | 7.2% | 3.6% |
| 10% to 20% | 296 | 14.5% | 12.5% |
| 20% to 35% | 255 | 26.6% | 30.2% |
| 35% to 50% | 202 | 42.2% | 41.6% |
| 50% to 70% | 259 | 59.2% | 64.5% |
| 70% to 100% | 236 | 81.1% | 79.2% |

### Top 10

| Forecast | Cases | Mean forecast | Happened |
|---|---|---|---|
| 0% to 2% | 1 | 1.9% | 0.0% |
| 2% to 5% | 6 | 3.8% | 16.7% |
| 5% to 10% | 81 | 8.7% | 3.7% |
| 10% to 20% | 590 | 15.5% | 8.1% |
| 20% to 35% | 984 | 26.8% | 23.2% |
| 35% to 50% | 660 | 42.0% | 50.8% |
| 50% to 70% | 454 | 59.2% | 71.1% |
| 70% to 100% | 1166 | 89.4% | 86.8% |

## Win log loss by season

| Season | Grid slot rates | Plackett-Luce, all features |
|---|---|---|
| 2018 | 0.1199 | 0.1187 |
| 2019 | 0.1091 | 0.1109 |
| 2020 | 0.1210 | 0.1188 |
| 2021 | 0.1241 | 0.1141 |
| 2022 | 0.1320 | 0.1149 |
| 2023 | 0.1100 | 0.0772 |
| 2024 | 0.1246 | 0.1252 |
| 2025 | 0.0906 | 0.1045 |
| 2026 | 0.0891 | 0.1003 |

## Limits

- The model is about the finishing order of the drivers who started. It has no separate model of retirements; the lower sharpness it learns for the back of the order is how it accounts for them.
- Expected points use the current scoring system for every season, without the fastest-lap point or sprints.
- Strengths are linear in the features and the noise has the same size for every driver and race.
