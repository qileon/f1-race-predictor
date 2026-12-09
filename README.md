# F1 Race Predictor

Chances of a win, a podium and points for every Formula 1 driver, from information known before the race, with proper backtesting and a split between driver skill and car performance.

**What worked and what did not: [docs/findings.md](docs/findings.md).**

See [docs/design.md](docs/design.md) for the idea and [docs/implementation-plan.md](docs/implementation-plan.md) for the plan.

## Status

- **Data:** race results and qualifying for 2014-2026 from the Jolpica-F1 API, cached locally and built into one table (one row per driver per race).
- **Evaluation:** a leakage-safe harness. A predictor only ever sees earlier races plus the pre-race columns of the race it predicts, and tests check that scrambling the results of the race and everything after it does not change a prediction.
- **Baselines:** three simple predictors scored on 195 races (2018-2026), see [docs/baseline-results.md](docs/baseline-results.md).
- **Features and model:** a LightGBM ranker on current-race, form, track-history and driver-career features, refit every season, compared with the grid baseline in [docs/model-results.md](docs/model-results.md).
- **Per-driver models:** a separate model for each driver was tried and is clearly worse than one shared model.
- **Qualifying pace:** the qualifying lap times are in the race table, and a hierarchical Bayesian model (NumPyro) splits each driver's gap to pole into a car part and a driver part, see [docs/stage-3-plan.md](docs/stage-3-plan.md) and [docs/skill-results.md](docs/skill-results.md).
- **Probabilities:** a Plackett-Luce model, fitted on earlier races and simulated, gives every driver's chance to win, to finish on the podium and in the top 10, scored with log loss and Brier score in [docs/probability-results.md](docs/probability-results.md).
- **Qualifying forecast:** before qualifying, the chance of pole, front three and top 10, using the weekend's practice laps from OpenF1 (2023 on), see [docs/qualifying-results.md](docs/qualifying-results.md).
- **Website:** a static site shows every forecast next to the result, what was on record when it missed, and the pace of the cars, see [Website](#website).
- **Automatic update:** a scheduled GitHub Actions workflow refreshes the data over race weekends.

## Baseline results (2018-2026, 195 races)

| Baseline | Spearman | Mean position error | Winner hit | Podium overlap (of 3) |
|---|---|---|---|---|
| Grid order | 0.623 | 3.5 | 54% | 2.05 |
| Championship order | 0.597 | 3.8 | 45% | 1.74 |
| Previous race order | 0.448 | 4.5 | 36% | 1.57 |

"Everyone finishes where they started" is the bar a model has to beat.

## Model results (2018-2026, 195 races)

| Predictor | Spearman | Mean position error | Winner hit | Podium overlap (of 3) |
|---|---|---|---|---|
| Grid order | 0.623 | 3.52 | 54% | 2.05 |
| Ranker, grid only | 0.619 | 3.56 | 54% | 2.05 |
| Ranker, + current-race features | 0.634 | 3.58 | 45% | 1.97 |
| Ranker, + form | 0.643 | 3.50 | 43% | 1.92 |
| Ranker, + track history | 0.644 | 3.50 | 44% | 1.94 |
| Ranker, + driver career | 0.643 | 3.51 | 41% | 1.92 |
| Ranker, + qualifying pace | 0.642 | 3.53 | 43% | 1.89 |
| One model per driver | 0.486 | 4.46 | 27% | 1.50 |

The extra features improve the order of the whole field a little (Spearman +0.02), but the model is worse than the grid at picking the winner and the podium. A separate model per driver is much worse than the shared one: each driver has too few races for 22 features, and a driver's own model beat the shared one for only 1 of 27 drivers. Details and per-season numbers are in [docs/model-results.md](docs/model-results.md).

Adding the qualifying lap time gaps did not improve the ranker further.

## Car or driver? (2014-2026)

The skill model measures pace as the gap to the pole sitter in percent of a lap. Results in [docs/skill-results.md](docs/skill-results.md):

- The cars differ more than the drivers in every season, but by very different amounts: about 5 times more in 2014, only about 1.2 times more in 2023, when the field was tightest.
- Per season, the quickest car and the car ranking come out plausible (Mercedes through 2021, Ferrari in 2022, McLaren in 2025), and the largest driver advantage over a career belongs to Verstappen (about +0.6% of a lap in the same car as the average driver).
- Intervals are wide for drivers who always had the same teammate. The model is about qualifying, not race pace.

## Race probabilities (2018-2026, 195 races)

Log loss of the chance given to each event (lower is better):

| Forecast | Win | Podium | Top 10 |
|---|---|---|---|
| Everyone equally likely | 0.197 | 0.420 | 0.693 |
| How often each grid slot won, in earlier races | 0.113 | 0.232 | 0.512 |
| Plackett-Luce, grid only | 0.116 | 0.236 | 0.526 |
| Plackett-Luce, + qualifying pace | 0.114 | 0.222 | 0.503 |
| Plackett-Luce, all features | 0.109 | 0.217 | 0.502 |

The grid alone already says most of it. The model beats the grid slot rates on all three events, but for the win only by a little, and in 2025 and 2026 it was worse for the win. A first version with one noise level for the whole order was too timid at the front; letting the model learn that the front of a race follows the strengths closely, while the back is close to random, fixed that. The forecasts are close to calibrated: drivers given 20 to 35% to win won 31% of the time. Reliability tables and per-season numbers are in [docs/probability-results.md](docs/probability-results.md).

## Website

**Live at https://qileon.github.io/f1-race-predictor/**

The site in `site/` shows:

- for every race since 2018, the forecast next to the result, with a short scorecard: winner, podium and top 10 hits, the biggest surprises, and from 2023 the safety cars, penalties and weather;
- for every qualifying since 2023, the forecast made after practice;
- how quick each team's car was at every race, and the car-versus-driver split.

```
python -m http.server 8000 --directory site        # then open http://localhost:8000
```

## Keeping it up to date

```
python -m f1predictor.update            # new results, practice and the next race
python -m f1predictor.update --skill    # also refit the car and driver pace model (slow)
```

The workflow in `.github/workflows/update-data.yml` runs the same command every three hours from Friday to Monday and commits what changed in `site/data`; `.github/workflows/pages.yml` then publishes the site. It can also be started by hand from the Actions tab. The next race appears once its qualifying is over, and a new season needs no code change. GitHub switches scheduled workflows off after 60 days without activity in a repository, so after a long winter break it may have to be switched on again in the Actions tab.

## Setup

```
pip install -e ".[dev]"
python -m pytest
python -m f1predictor.data.build        # download and build the race table
python -m f1predictor.data.practice     # practice sessions, 2023 on
python -m f1predictor.eval.run_baselines
python -m f1predictor.eval.run_models   # ranking models, a few minutes
python -m f1predictor.eval.run_skill    # driver and car skill model, a few minutes
python -m f1predictor.eval.run_probabilities  # race probabilities, a few minutes
python -m f1predictor.eval.run_qualifying     # qualifying forecast, with and without practice
python -m f1predictor.eval.run_review         # how often the published forecasts were right
```

Downloaded data is cached outside the repository. Set `F1_DATA_DIR` to choose where. Race results and qualifying come from the [Jolpica-F1 API](https://github.com/jolpica/jolpica-f1), practice and race events from [OpenF1](https://openf1.org). This project is not affiliated with Formula 1.
