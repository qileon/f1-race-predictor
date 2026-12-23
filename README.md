# F1 Race Predictor

Chances of a win, a podium and points for every Formula 1 driver, worked out before the race from what is known at that point, tested on every race since 2018 and set next to what really happened.

**Live site: https://qileon.github.io/f1-race-predictor/**

![The race page: the forecast set next to the real result](docs/img/race-page.webp)

## In short

- **The starting grid is very hard to beat.** As a list of names, the forecast picks the winner in 54% of races, exactly as often as "the pole sitter wins".
- **What the model adds is probabilities.** It gives every driver a chance of a win, a podium and points, and those chances are closer to what happens than the historical rate of each grid slot: clearly for the podium and the points, only a little for the win.
- **Practice laps help the qualifying forecast,** by a small but measurable amount.
- **The car matters more than the driver** in every season, from about 1.2 times more (2023) to 5 times more (2014).

The full story, including what did not work, is in [docs/findings.md](docs/findings.md).

## What is on the site

- **Race forecast:** for every race since 2018, the forecast made before the start next to the real result: how many places each driver gained or lost against it, and what is on record for them (retirements, penalties, grid drops). From 2023 also the safety cars, red flags and rain.
- **Qualifying forecast:** for every weekend since 2023, the chance of pole, front three and top 10, made after the practice sessions.
- **Fastest cars:** where each team's car ranked in qualifying at every race, and the car and driver pace of the season.
- **Car or driver?:** how much of the pace comes from the car and how much from the driver, season by season.

The site updates itself over race weekends: the next race appears once its qualifying is over, and the result once it has been run.

![The fastest cars page: rank of every car at every race](docs/img/pace-page.webp)

## How it works

- **Data:** race results and qualifying for 2014-2026 from the Jolpica-F1 API, built into one table with one row per driver per race. Practice laps, race control messages and weather come from OpenF1 (2023 on).
- **No peeking:** a predictor only ever sees earlier races plus what is known before the race it predicts. Tests check that scrambling the result of the race, and of everything after it, does not change a forecast.
- **Ranking model:** a LightGBM ranker on current-race, form, track-history and driver-career features, refit every season and compared with simple baselines.
- **Probabilities:** a Plackett-Luce model fitted on earlier races, simulated many times to give each driver's chance to win, to finish on the podium and in the top 10. The front of a race follows the strengths closely and the back is close to random, and the model learns how much of each.
- **Qualifying forecast:** the same kind of model on qualifying orders, with the gap of each driver's best practice lap to the quickest one as an extra input.
- **Car or driver:** a hierarchical Bayesian model (NumPyro) splits each qualifying gap to pole into a car part and a driver part. Teammates share the car part, so the difference between them separates the drivers.
- **Race facts:** retirements, penalties, safety cars and weather are shown next to each forecast but never used as inputs, since none of them is known before the start.

## Results

### Picking names (2018-2026, 195 races)

Spearman measures how closely the predicted order matches the finishing order (1 is a perfect match). Mean position error is the average number of places a prediction misses by, so lower is better. Winner hit is the percentage of races where the predicted winner won. Podium overlap counts correct top-three picks in any order. For example, grid order scored 2.05 because an average of 2.05 of the first three starters finished on the podium.

| Predictor | Spearman | Mean position error | Winner hit | Podium overlap (of 3) |
|---|---|---|---|---|
| Grid order | 0.623 | 3.52 | 54% | 2.05 |
| Championship order | 0.597 | 3.8 | 45% | 1.74 |
| Previous race order | 0.448 | 4.5 | 36% | 1.57 |
| Ranker, grid only | 0.619 | 3.56 | 54% | 2.05 |
| Ranker, + current-race features | 0.634 | 3.58 | 45% | 1.97 |
| Ranker, + form | 0.643 | 3.50 | 43% | 1.92 |
| Ranker, + track history | 0.644 | 3.50 | 44% | 1.94 |
| Ranker, + driver career | 0.643 | 3.51 | 41% | 1.92 |
| Ranker, + qualifying pace | 0.642 | 3.53 | 43% | 1.89 |
| One model per driver | 0.486 | 4.46 | 27% | 1.50 |

The extra features improve the order of the whole field a little (Spearman +0.02), but the ranker is worse than the grid at picking the winner and the podium. A separate model per driver is much worse than one shared model: each driver has too few races for 22 features. Details in [docs/baseline-results.md](docs/baseline-results.md) and [docs/model-results.md](docs/model-results.md).

### Probabilities (2018-2026, 195 races)

Log loss of the chance given to each event, lower is better:

| Forecast | Win | Podium | Top 10 |
|---|---|---|---|
| Everyone equally likely | 0.197 | 0.420 | 0.693 |
| How often each grid slot won, in earlier races | 0.113 | 0.232 | 0.512 |
| Plackett-Luce, grid only | 0.116 | 0.236 | 0.526 |
| Plackett-Luce, + qualifying pace | 0.114 | 0.222 | 0.503 |
| Plackett-Luce, all features | 0.109 | 0.217 | 0.502 |

The model beats the grid slot rates on all three events, but for the win only by a little, and in 2025 and 2026 it was worse for the win. The chances are close to honest: drivers given 20 to 35% to win won 31% of the time. Reliability tables and per-season numbers are in [docs/probability-results.md](docs/probability-results.md).

### More

- Qualifying forecast and the effect of practice: [docs/qualifying-results.md](docs/qualifying-results.md)
- Car and driver pace of every season: [docs/skill-results.md](docs/skill-results.md)
- How often the published forecasts were right, and what was on record when they missed: [docs/review-results.md](docs/review-results.md)

## Keeping it up to date

```
python -m f1predictor.update            # new results, practice and the next race
python -m f1predictor.update --skill    # also refit the car and driver pace model (slow)
```

The workflow in `.github/workflows/update-data.yml` runs the same command every three hours from Friday to Monday and commits what changed in `site/data`; `.github/workflows/pages.yml` then publishes the site. Both can also be started by hand from the Actions tab. A new season needs no code change. GitHub switches scheduled workflows off after 60 days without activity in a repository; `.github/workflows/keep-alive.yml` switches them on again every week so the update survives the winter break.

## Run it yourself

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
python -m f1predictor.export_site --live      # write the data files of the site
python -m http.server 8000 --directory site   # then open http://localhost:8000
```

Downloaded data is cached outside the repository; set `F1_DATA_DIR` to choose where. The original idea and plan are in [docs/design.md](docs/design.md) and [docs/implementation-plan.md](docs/implementation-plan.md).

## Data

Race results and qualifying come from the [Jolpica-F1 API](https://github.com/jolpica/jolpica-f1), practice, race control and weather from [OpenF1](https://openf1.org). This is an independent hobby project and is not affiliated with Formula 1.
