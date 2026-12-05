# Model results

A LightGBM ranking model (lambdarank) on growing sets of pre-race features, against the grid baseline, on the same 195 test races (2018-2026). Each model is refit at the start of every season on all earlier races and predicts a season it has never seen. Settings are fixed in advance; none were tuned on the test seasons (the one change from LightGBM's defaults, a linear label gain, was chosen on 2018-2021 only). The metrics are explained in [baseline-results.md](baseline-results.md).

- `grid_only`: grid position only, a sanity check that the model alone adds nothing on top of the grid.
- `+current`: grid, qualifying position, field size, grid position against the teammate.
- `+form`: adds recent form of the driver and of the team, DNF rates, championship standing.
- `+track`: adds the driver's and the team's history at this circuit.
- `+career`: adds age, experience, recent trend and performance against the teammate.

## Comparison over all test races

| Predictor | Spearman | Kendall | MAE | NDCG@10 | Winner hit | Podium overlap | Races |
|---|---|---|---|---|---|---|---|
| grid_order | 0.623 | 0.500 | 3.516 | 0.878 | 0.538 | 2.046 | 195 |
| grid_only | 0.619 | 0.495 | 3.555 | 0.878 | 0.538 | 2.046 | 195 |
| +current | 0.634 | 0.499 | 3.584 | 0.872 | 0.446 | 1.974 | 195 |
| +form | 0.643 | 0.513 | 3.503 | 0.875 | 0.426 | 1.923 | 195 |
| +track | 0.644 | 0.515 | 3.496 | 0.876 | 0.441 | 1.938 | 195 |
| +career | 0.643 | 0.510 | 3.513 | 0.874 | 0.405 | 1.918 | 195 |

## Against grid_order

Models that beat grid_order on both Spearman and MAE overall: +form, +track, +career. Both the winner hit rate and the podium overlap are lower than grid_order for: +current, +form, +track, +career. A better overall order does not mean a better prediction of the front.

- **grid_only:** Spearman 0.619 vs 0.623 (-0.004), MAE 3.55 vs 3.52 (+0.04). Spearman worse in 2018, 2019, 2020, 2022, 2024, 2025, 2026; MAE worse in 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026. Top of the order: winner hit 0.538 vs 0.538, podium overlap 2.05 vs 2.05, NDCG@10 0.878 vs 0.878.
- **+current:** Spearman 0.634 vs 0.623 (+0.010), MAE 3.58 vs 3.52 (+0.07). Spearman worse in 2020; MAE worse in 2018, 2019, 2020, 2021, 2022, 2024, 2025. Top of the order: winner hit 0.446 vs 0.538, podium overlap 1.97 vs 2.05, NDCG@10 0.872 vs 0.878.
- **+form:** Spearman 0.643 vs 0.623 (+0.020), MAE 3.50 vs 3.52 (-0.01). Spearman worse in 2018, 2019, 2020; MAE worse in 2018, 2019, 2020, 2021, 2024, 2025. Top of the order: winner hit 0.426 vs 0.538, podium overlap 1.92 vs 2.05, NDCG@10 0.875 vs 0.878.
- **+track:** Spearman 0.644 vs 0.623 (+0.021), MAE 3.50 vs 3.52 (-0.02). Spearman worse in 2018, 2020, 2025; MAE worse in 2018, 2019, 2021, 2024, 2025. Top of the order: winner hit 0.441 vs 0.538, podium overlap 1.94 vs 2.05, NDCG@10 0.876 vs 0.878.
- **+career:** Spearman 0.643 vs 0.623 (+0.019), MAE 3.51 vs 3.52 (-0.00). Spearman worse in 2018, 2019; MAE worse in 2018, 2019, 2021, 2024. Top of the order: winner hit 0.405 vs 0.538, podium overlap 1.92 vs 2.05, NDCG@10 0.874 vs 0.878.

## Spearman by season

| Season | grid_order | grid_only | +current | +form | +track | +career |
|---|---|---|---|---|---|---|
| 2018 | 0.578 | 0.573 | 0.586 | 0.553 | 0.577 | 0.554 |
| 2019 | 0.625 | 0.616 | 0.630 | 0.624 | 0.625 | 0.622 |
| 2020 | 0.600 | 0.592 | 0.592 | 0.584 | 0.596 | 0.603 |
| 2021 | 0.649 | 0.649 | 0.651 | 0.684 | 0.671 | 0.677 |
| 2022 | 0.527 | 0.525 | 0.540 | 0.569 | 0.590 | 0.582 |
| 2023 | 0.586 | 0.588 | 0.598 | 0.641 | 0.630 | 0.630 |
| 2024 | 0.730 | 0.719 | 0.742 | 0.737 | 0.741 | 0.738 |
| 2025 | 0.651 | 0.647 | 0.653 | 0.652 | 0.640 | 0.652 |
| 2026 | 0.644 | 0.643 | 0.686 | 0.713 | 0.702 | 0.701 |
| all | 0.623 | 0.619 | 0.634 | 0.643 | 0.644 | 0.643 |

## Mean position error by season

| Season | grid_order | grid_only | +current | +form | +track | +career |
|---|---|---|---|---|---|---|
| 2018 | 3.82 | 3.87 | 3.96 | 4.05 | 3.91 | 4.03 |
| 2019 | 3.49 | 3.57 | 3.57 | 3.61 | 3.64 | 3.62 |
| 2020 | 3.76 | 3.84 | 3.84 | 3.81 | 3.73 | 3.75 |
| 2021 | 3.21 | 3.23 | 3.50 | 3.27 | 3.31 | 3.30 |
| 2022 | 3.94 | 3.95 | 3.95 | 3.78 | 3.63 | 3.75 |
| 2023 | 3.75 | 3.75 | 3.74 | 3.48 | 3.50 | 3.52 |
| 2024 | 2.90 | 2.96 | 2.92 | 3.02 | 3.02 | 3.04 |
| 2025 | 3.34 | 3.37 | 3.43 | 3.37 | 3.44 | 3.34 |
| 2026 | 3.57 | 3.60 | 3.50 | 3.30 | 3.40 | 3.41 |
| all | 3.52 | 3.55 | 3.58 | 3.50 | 3.50 | 3.51 |

## Feature importance of the last model (+career)

Share of the total gain of the splits that used each feature, in the model fit at the start of the last test season. It shows what the model leaned on, not what causes a result.

| Feature | Share of gain (%) |
|---|---|
| qualifying_position | 50.7 |
| grid_position | 18.7 |
| championship_rank | 6.0 |
| team_avg_finish_5 | 3.2 |
| points_before_race | 2.6 |
| driver_circuit_avg_gain | 2.0 |
| driver_avg_finish_5 | 2.0 |
| team_circuit_avg_finish | 1.9 |
| driver_form_trend | 1.7 |
| driver_age | 1.7 |
| driver_circuit_avg_finish | 1.6 |
| team_avg_gain_5 | 1.5 |
| races_with_team | 1.4 |
| driver_vs_teammate_10 | 1.2 |
| driver_avg_gain_5 | 1.2 |
| driver_starts | 1.0 |
| grid_vs_teammate | 0.9 |
| team_dnf_rate_10 | 0.4 |
| driver_dnf_rate_10 | 0.3 |
| driver_circuit_starts | 0.1 |
| field_size | 0.0 |
| is_rookie | 0.0 |
