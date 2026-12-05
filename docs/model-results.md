# Model results

A LightGBM ranking model (lambdarank) on growing sets of pre-race features, against the grid baseline, on the same 195 test races (2018-2026). Each model is refit at the start of every season on all earlier races and predicts a season it has never seen. Settings are fixed in advance; none were tuned on the test seasons (the one change from LightGBM's defaults, a linear label gain, was chosen on 2018-2021 only). The metrics are explained in [baseline-results.md](baseline-results.md).

- `grid_only`: grid position only, a sanity check that the model alone adds nothing on top of the grid.
- `+current`: grid, qualifying position, field size, grid position against the teammate.
- `+form`: adds recent form of the driver and of the team, DNF rates, championship standing.
- `+track`: adds the driver's and the team's history at this circuit.
- `+career`: adds age, experience, recent trend and performance against the teammate.
- `+pace`: adds the qualifying lap time gap to pole, in percent, for the driver and the team, this race and recently.

## Comparison over all test races

| Predictor | Spearman | Kendall | MAE | NDCG@10 | Winner hit | Podium overlap | Races |
|---|---|---|---|---|---|---|---|
| grid_order | 0.623 | 0.500 | 3.516 | 0.878 | 0.538 | 2.046 | 195 |
| grid_only | 0.619 | 0.495 | 3.555 | 0.878 | 0.538 | 2.046 | 195 |
| +current | 0.634 | 0.499 | 3.584 | 0.872 | 0.446 | 1.974 | 195 |
| +form | 0.643 | 0.513 | 3.503 | 0.875 | 0.426 | 1.923 | 195 |
| +track | 0.644 | 0.515 | 3.496 | 0.876 | 0.441 | 1.938 | 195 |
| +career | 0.643 | 0.510 | 3.513 | 0.874 | 0.405 | 1.918 | 195 |
| +pace | 0.642 | 0.511 | 3.526 | 0.873 | 0.431 | 1.892 | 195 |
| per_driver | 0.486 | 0.360 | 4.459 | 0.823 | 0.267 | 1.497 | 195 |

## Against grid_order

Models that beat grid_order on both Spearman and MAE overall: +form, +track, +career. Both the winner hit rate and the podium overlap are lower than grid_order for: +current, +form, +track, +career, +pace, per_driver. A better overall order does not mean a better prediction of the front.

- **grid_only:** Spearman 0.619 vs 0.623 (-0.004), MAE 3.55 vs 3.52 (+0.04). Spearman worse in 2018, 2019, 2020, 2022, 2024, 2025, 2026; MAE worse in 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026. Top of the order: winner hit 0.538 vs 0.538, podium overlap 2.05 vs 2.05, NDCG@10 0.878 vs 0.878.
- **+current:** Spearman 0.634 vs 0.623 (+0.010), MAE 3.58 vs 3.52 (+0.07). Spearman worse in 2020; MAE worse in 2018, 2019, 2020, 2021, 2022, 2024, 2025. Top of the order: winner hit 0.446 vs 0.538, podium overlap 1.97 vs 2.05, NDCG@10 0.872 vs 0.878.
- **+form:** Spearman 0.643 vs 0.623 (+0.020), MAE 3.50 vs 3.52 (-0.01). Spearman worse in 2018, 2019, 2020; MAE worse in 2018, 2019, 2020, 2021, 2024, 2025. Top of the order: winner hit 0.426 vs 0.538, podium overlap 1.92 vs 2.05, NDCG@10 0.875 vs 0.878.
- **+track:** Spearman 0.644 vs 0.623 (+0.021), MAE 3.50 vs 3.52 (-0.02). Spearman worse in 2018, 2020, 2025; MAE worse in 2018, 2019, 2021, 2024, 2025. Top of the order: winner hit 0.441 vs 0.538, podium overlap 1.94 vs 2.05, NDCG@10 0.876 vs 0.878.
- **+career:** Spearman 0.643 vs 0.623 (+0.019), MAE 3.51 vs 3.52 (-0.00). Spearman worse in 2018, 2019; MAE worse in 2018, 2019, 2021, 2024. Top of the order: winner hit 0.405 vs 0.538, podium overlap 1.92 vs 2.05, NDCG@10 0.874 vs 0.878.
- **+pace:** Spearman 0.642 vs 0.623 (+0.019), MAE 3.53 vs 3.52 (+0.01). Spearman worse in 2018, 2020; MAE worse in 2018, 2021, 2024, 2025. Top of the order: winner hit 0.431 vs 0.538, podium overlap 1.89 vs 2.05, NDCG@10 0.873 vs 0.878.
- **per_driver:** Spearman 0.486 vs 0.623 (-0.137), MAE 4.46 vs 3.52 (+0.94). Spearman worse in 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026; MAE worse in 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026. Top of the order: winner hit 0.267 vs 0.538, podium overlap 1.50 vs 2.05, NDCG@10 0.823 vs 0.878.

## Spearman by season

| Season | grid_order | grid_only | +current | +form | +track | +career | +pace | per_driver |
|---|---|---|---|---|---|---|---|---|
| 2018 | 0.578 | 0.573 | 0.586 | 0.553 | 0.577 | 0.554 | 0.569 | 0.505 |
| 2019 | 0.625 | 0.616 | 0.630 | 0.624 | 0.625 | 0.622 | 0.650 | 0.544 |
| 2020 | 0.600 | 0.592 | 0.592 | 0.584 | 0.596 | 0.603 | 0.593 | 0.452 |
| 2021 | 0.649 | 0.649 | 0.651 | 0.684 | 0.671 | 0.677 | 0.662 | 0.437 |
| 2022 | 0.527 | 0.525 | 0.540 | 0.569 | 0.590 | 0.582 | 0.561 | 0.269 |
| 2023 | 0.586 | 0.588 | 0.598 | 0.641 | 0.630 | 0.630 | 0.635 | 0.597 |
| 2024 | 0.730 | 0.719 | 0.742 | 0.737 | 0.741 | 0.738 | 0.734 | 0.590 |
| 2025 | 0.651 | 0.647 | 0.653 | 0.652 | 0.640 | 0.652 | 0.651 | 0.567 |
| 2026 | 0.644 | 0.643 | 0.686 | 0.713 | 0.702 | 0.701 | 0.696 | 0.395 |
| all | 0.623 | 0.619 | 0.634 | 0.643 | 0.644 | 0.643 | 0.642 | 0.486 |

## Mean position error by season

| Season | grid_order | grid_only | +current | +form | +track | +career | +pace | per_driver |
|---|---|---|---|---|---|---|---|---|
| 2018 | 3.82 | 3.87 | 3.96 | 4.05 | 3.91 | 4.03 | 3.93 | 4.36 |
| 2019 | 3.49 | 3.57 | 3.57 | 3.61 | 3.64 | 3.62 | 3.45 | 4.20 |
| 2020 | 3.76 | 3.84 | 3.84 | 3.81 | 3.73 | 3.75 | 3.75 | 4.47 |
| 2021 | 3.21 | 3.23 | 3.50 | 3.27 | 3.31 | 3.30 | 3.41 | 4.70 |
| 2022 | 3.94 | 3.95 | 3.95 | 3.78 | 3.63 | 3.75 | 3.85 | 5.44 |
| 2023 | 3.75 | 3.75 | 3.74 | 3.48 | 3.50 | 3.52 | 3.53 | 3.83 |
| 2024 | 2.90 | 2.96 | 2.92 | 3.02 | 3.02 | 3.04 | 3.08 | 4.03 |
| 2025 | 3.34 | 3.37 | 3.43 | 3.37 | 3.44 | 3.34 | 3.37 | 4.00 |
| 2026 | 3.57 | 3.60 | 3.50 | 3.30 | 3.40 | 3.41 | 3.46 | 5.17 |
| all | 3.52 | 3.55 | 3.58 | 3.50 | 3.50 | 3.51 | 3.53 | 4.46 |

## Per-driver models (experiment)

Every driver with at least 30 earlier starts at the start of a season gets his own ridge regression, trained only on his own earlier races, predicting his finishing position from the same features. Everyone else gets the shared model's position. Own and shared predictions are not on exactly the same scale (own ones are continuous, shared ones are whole ranks), which is a limitation of the experiment.

A separate model per driver did not improve on the shared model with the same features (+career): Spearman 0.486 vs 0.643, MAE 4.46 vs 3.51, winner hit 0.267 vs 0.405.

Among the 27 drivers who had their own model, it was better for 1 of 27 drivers (lower mean position error than the shared model on the same races), listed best first:

| Driver | Races | MAE shared | MAE own | Difference |
|---|---|---|---|---|
| ericsson | 21 | 4.38 | 3.52 | -0.86 |
| kvyat | 38 | 3.66 | 3.66 | +0.00 |
| kevin_magnussen | 125 | 3.75 | 3.98 | +0.23 |
| hamilton | 194 | 2.62 | 2.91 | +0.29 |
| ricciardo | 128 | 3.95 | 4.27 | +0.32 |
| max_verstappen | 195 | 3.21 | 3.60 | +0.39 |
| bottas | 171 | 3.40 | 3.98 | +0.58 |
| grosjean | 57 | 3.58 | 4.18 | +0.60 |
| stroll | 172 | 3.73 | 4.41 | +0.68 |
| sainz | 194 | 3.93 | 4.64 | +0.71 |
| raikkonen | 79 | 3.59 | 4.39 | +0.80 |
| zhou | 24 | 3.29 | 4.29 | +1.00 |
| vettel | 101 | 3.66 | 4.71 | +1.05 |
| alonso | 157 | 3.43 | 4.64 | +1.22 |
| hulkenberg | 139 | 3.91 | 5.20 | +1.29 |
| norris | 136 | 3.31 | 4.62 | +1.32 |
| ocon | 148 | 3.51 | 4.95 | +1.45 |
| tsunoda | 73 | 3.33 | 4.78 | +1.45 |
| gasly | 153 | 3.41 | 4.90 | +1.50 |
| perez | 169 | 4.08 | 5.65 | +1.57 |
| piastri | 46 | 3.61 | 5.39 | +1.78 |
| giovinazzi | 22 | 2.95 | 5.45 | +2.50 |
| leclerc | 153 | 3.74 | 6.25 | +2.51 |
| latifi | 22 | 3.14 | 6.27 | +3.14 |
| russell | 136 | 3.14 | 6.68 | +3.54 |
| albon | 113 | 3.42 | 6.96 | +3.55 |
| lawson | 22 | 3.14 | 10.68 | +7.55 |

## Feature importance of the last model (+pace)

Share of the total gain of the splits that used each feature, in the model fit at the start of the last test season. It shows what the model leaned on, not what causes a result.

| Feature | Share of gain (%) |
|---|---|
| qualifying_position | 47.3 |
| grid_position | 18.5 |
| championship_rank | 5.8 |
| team_avg_finish_5 | 3.0 |
| driver_quali_gap_5 | 3.0 |
| quali_gap_pct | 2.3 |
| points_before_race | 1.8 |
| team_quali_gap_5 | 1.6 |
| driver_circuit_avg_finish | 1.6 |
| driver_vs_teammate_10 | 1.6 |
| driver_circuit_avg_gain | 1.5 |
| races_with_team | 1.4 |
| driver_form_trend | 1.4 |
| team_circuit_avg_finish | 1.3 |
| driver_starts | 1.3 |
| team_avg_gain_5 | 1.3 |
| driver_avg_finish_5 | 1.3 |
| driver_age | 1.2 |
| team_quali_gap_pct | 0.9 |
| driver_avg_gain_5 | 0.7 |
| grid_vs_teammate | 0.6 |
| team_dnf_rate_10 | 0.3 |
| driver_dnf_rate_10 | 0.3 |
| driver_circuit_starts | 0.2 |
| field_size | 0.0 |
| is_rookie | 0.0 |
