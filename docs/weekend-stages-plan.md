# Forecasts through the race weekend

So far the site only shows one forecast per race, made after qualifying and compared with the result afterwards. This plan adds a second forecast before qualifying and lets the site show a race that has not been run yet.

## Stages of a weekend

1. **After practice, before qualifying:** a qualifying forecast. Chance of pole, of the front row and of the top 10, and the expected qualifying position, for every driver.
2. **After qualifying, before the race:** the race forecast we already have (win, podium, top 10, expected finish and points), now also shown for a race that has not happened.
3. **After the race:** the result is added and the forecast is compared with it.

## Data

- Jolpica stays the source for history, results and qualifying.
- Practice sessions come from OpenF1 (`api.openf1.org`), which needs no account. It covers 2023 onwards, so the practice history is about four seasons. FastF1 would go back to 2018, but it now needs an F1 TV subscription, so it is not used.
- OpenF1 also gives qualifying and practice results of the current weekend sooner than Jolpica. Drivers are matched between the two sources by their three-letter code and the season.
- Downloads are cached in the ignored `data/` folder, one file per session.

## Practice features

For every driver and weekend, from the practice sessions that were run (sprint weekends have only one):

- gap of the best lap to the quickest lap of the session, in percent
- gap of the team's best lap to the quickest lap, in percent
- the better of the driver's gaps over the sessions, and the number of sessions with a time

A missing session is a missing value, like every other feature. Laps are only the driver's own best lap; no fuel or tyre correction, since both are unknown.

## Models

- **Qualifying forecast:** the same Plackett-Luce simulation as the race forecast, with the order of qualifying as the target. Features: the history features already used (car and driver qualifying pace, form, circuit record) plus the practice features.
- **Race forecast:** unchanged, with the practice features as an optional extra, so we can see whether they help once the grid is known.

## How it is judged

- Hyperparameters and the choice of practice features are fixed on 2023 and 2024 only. 2025 and 2026 are the test seasons for this part, scored in the same walk-forward way as before.
- The model with practice features is compared with the same model without them, on the same races, so any gain is due to practice and not to the shorter window.
- If practice does not help, the report says so and the site keeps the simpler forecast.
- The test window is only about 40 races, so differences will carry a lot of noise. The report states this.

## Site

- The race page gets a choice between the qualifying forecast and the race forecast.
- An upcoming race is marked as such: forecast only, no result.
- A command (`python -m f1predictor.export_site --live`) fetches the newest sessions and rewrites the data. Scheduling it can come later.

## Automation

The goal is that nobody has to run anything during a race weekend.

- A scheduled GitHub Actions job runs every few hours from Friday to Monday. It asks OpenF1 which sessions have finished and compares that with a small state file in the repository (the sessions already processed).
- Practice finished: it writes the qualifying forecast. Qualifying finished: it writes the race forecast. Race finished: it adds the result, scores the forecast and refits the models on the new race.
- "Training itself" means the models are refitted on all races up to that point every time something new has to be forecast. This is how the walk-forward evaluation already works, so the live forecast is made exactly like the tested ones. The slow skill model (car and driver pace) is refitted once after each race, not at every session.
- The job commits the new data files and the site is republished from them. If a step fails, the old data stays and the job reports the failure.
- This needs GitHub Actions and GitHub Pages to be switched on for the repository. That is a separate decision and stays off until it is made.

## Order of work

1. OpenF1 client with cache, and the driver matching.
2. Race forecast for the Abu Dhabi Grand Prix from today's qualifying result, shown on the site.
3. Practice features, the qualifying forecast model, and their scoring.
4. Stage choice on the site, live command, report.
5. The scheduled job, after the live command works by hand.

## Limits

- Practice laps say little about race pace: teams run different programmes and fuel loads.
- Four seasons of practice data is short, and the first forecasts of a season have little history.
- OpenF1 is a free community service. If it is down or changes, the live command fails and the site keeps its last data.
