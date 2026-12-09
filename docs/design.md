# F1 Race Predictor: Design

A personal project to model Formula 1 race results more rigorously than a typical "predict the winner" notebook, and to understand every part of it.

**Question:** given everything known before the race (including qualifying), how well can we predict each driver's finishing position, and can we express that with uncertainty and a split between driver skill and car performance?

## Goals

- A sound evaluation setup: time-based backtesting, simple baselines, leakage checks.
- A ranking model that predicts the full finishing order.
- A probabilistic model that separates driver skill from car performance, with a simulation on top that gives P(win), P(podium) and P(top 10) per driver.
- An honest write-up of what worked and what did not.

## Out of scope

Betting or profit claims, live in-race prediction, LLMs, pit-stop strategy.

A web app was out of scope at first too. A static site to show the forecasts was added at the end, once the models were done.

## Approach

Start with a ranking model (LightGBM) evaluated against simple baselines, then build a hierarchical Bayesian model of driver and car effects and simulate races from it.

1. Data and setup
2. Baselines and evaluation
3. Ranking model
4. Driver/car skill model
5. Simulation and probabilities
6. Write-up

See [implementation-plan.md](implementation-plan.md) for the details.
