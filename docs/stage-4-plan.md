# Stage 4 Plan: Race Probabilities and the Website

**Goal:** Turn the pre-race information into probabilities: for every driver in a race, the chance to win, to finish on the podium and to finish in the top 10, plus an expected finish with its spread. Score those probabilities honestly (log loss, Brier score, calibration) against simple alternatives, then show the results on a small static website.

**Why a simulation:** A ranking says who is expected to finish ahead of whom, not how sure we are. The race is simulated many times from a model of every driver's strength, and the share of simulated races in which a driver wins is his win probability. The same simulations give the expected finish, its spread and the expected points of every team.

## Global constraints

Everything in the Global Constraints of [implementation-plan.md](implementation-plan.md), [stage-2-plan.md](stage-2-plan.md) and [stage-3-plan.md](stage-3-plan.md) still applies, in particular:

- A prediction only uses what is known before the race: earlier races plus the pre-race columns of the race itself. Tests scramble the results of the race and everything after it and check that nothing changes.
- Settings are fixed in advance or chosen on seasons before the test seasons (2014-2017), never on the test seasons (2018-2026).
- Results are reported as measured, including when the model does not beat the simple alternative.

## The model

A Plackett-Luce model. Every driver gets a strength (a *utility*) that is a linear function of his pre-race features, and the finishing order is the order of strength plus independent random noise (Gumbel noise, which is exactly what makes the model a Plackett-Luce model). The weights are fitted by maximum likelihood on the full finishing orders of all earlier races, with a ridge penalty, and refit at the start of every season, like the ranker.

A first version with one noise level for the whole order was too timid: the front of a race follows the strengths closely, while the back is full of retirements and close to random, and a single noise level has to compromise between the two. So the model also learns a sharpness for each place of the order (the first place has the sharpness 1, places 2 to 11 each have their own, the rest share one), and the race is simulated place by place. The ridge penalty and the number of places with their own sharpness are chosen on 2016 and 2017.

It is chosen over the LightGBM ranker of Stage 2 because the ranker gives scores with no scale, so there is no way to turn them into probabilities, while this model is a probability model by construction.

## Tasks

### Task 20: Plackett-Luce model and simulation

- `fit` the weights on a list of races (a feature matrix and the finishing order of each), with a ridge penalty.
- `simulate` many finishing orders for one race from the strengths.
- `summarize` the simulated orders into P(win), P(podium), P(top 10), expected finish, its standard deviation and the expected points of every driver.

Tests: the fit recovers known weights from simulated races, probabilities sum to 1, 3 and 10, a stronger driver has higher probabilities, results are reproducible with a fixed seed.

### Task 21: Predictor of probabilities

`PlackettLucePredictor(groups, columns)` with the same shape as the other predictors, `(history, race) -> DataFrame` of probabilities, aligned to the race. Features come from the existing feature groups, standardised with the history's own mean and spread and imputed with the history's median. Tests include the scramble check.

### Task 22: Scoring the probabilities

Log loss and Brier score of the win, podium and top-10 events over the 195 test races, and a reliability table (what happened when we said 0-5%, 5-10%, and so on). Compared with:

- every driver equally likely;
- the historical rate of each grid position (P(win) of the pole sitter in earlier races, and so on);
- the same model with the grid only, and with more features added group by group.

Writes `docs/probability-results.md`. The ridge penalty is chosen on 2014-2017 only.

### Task 23: Export for the website

A command that writes the predictions of every test race, the car pace and the car-versus-driver numbers of the skill model into JSON files for the website.

### Task 24: The website

A static site (plain HTML, CSS and JavaScript, no build step) in `site/`, built from a design the author chose: a race page with the probability bars and expected finish, a car pace page, a car-versus-driver page and a short method page. Cars in the team colour mark the drivers' teams. The site reads the JSON of Task 23, and nothing on it is invented.

## Out of scope

Race pace from lap times, live predictions for races that are not in the data yet, circuit maps (the data has no track outlines), and publishing the site (switching on GitHub Pages is the author's decision).

## Done when

The probabilities are scored and the report says honestly how they compare with the simple alternatives, the export and the site work from real data, and everything is committed.
