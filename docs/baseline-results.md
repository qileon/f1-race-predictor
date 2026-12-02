# Baseline results

Simple predictors with no learning, scored on 195 races (2018-2026). Each sees only what is known before the race (history of earlier races plus the grid) and ranks the drivers. Any model has to beat these.

- **Spearman / Kendall:** rank correlation with the real finishing order (1 is perfect).
- **MAE:** mean absolute error in finishing positions (0 is perfect).
- **NDCG@10:** agreement on the top ten, rewarding the front of the order most (1 is perfect).
- **Winner hit:** share of races where the predicted winner won.
- **Podium overlap:** how many of the real top three were in the predicted top three (0 to 3).

## Comparison over all test races

| Baseline | Spearman | Kendall | MAE | NDCG@10 | Winner hit | Podium overlap | Races |
|---|---|---|---|---|---|---|---|
| grid_order | 0.623 | 0.500 | 3.516 | 0.878 | 0.538 | 2.046 | 195 |
| championship_order | 0.597 | 0.464 | 3.829 | 0.864 | 0.451 | 1.744 | 195 |
| previous_race_order | 0.448 | 0.339 | 4.464 | 0.824 | 0.359 | 1.569 | 195 |

## grid_order

Prediction: everyone finishes where they started.

| Season | Spearman | Kendall | MAE | NDCG@10 | Winner hit | Podium overlap | Races |
|---|---|---|---|---|---|---|---|
| 2018 | 0.578 | 0.462 | 3.824 | 0.864 | 0.476 | 2.095 | 21 |
| 2019 | 0.625 | 0.494 | 3.486 | 0.890 | 0.381 | 2.286 | 21 |
| 2020 | 0.600 | 0.466 | 3.765 | 0.862 | 0.588 | 2.059 | 17 |
| 2021 | 0.649 | 0.539 | 3.209 | 0.875 | 0.500 | 2.091 | 22 |
| 2022 | 0.527 | 0.420 | 3.941 | 0.837 | 0.455 | 1.909 | 22 |
| 2023 | 0.586 | 0.460 | 3.755 | 0.866 | 0.636 | 1.909 | 22 |
| 2024 | 0.730 | 0.593 | 2.896 | 0.914 | 0.458 | 2.000 | 24 |
| 2025 | 0.651 | 0.511 | 3.344 | 0.905 | 0.667 | 2.250 | 24 |
| 2026 | 0.644 | 0.532 | 3.570 | 0.881 | 0.682 | 1.818 | 22 |
| all | 0.623 | 0.500 | 3.516 | 0.878 | 0.538 | 2.046 | 195 |

## championship_order

Prediction: drivers finish in championship-standing order before the race (previous season's totals at the first race of a season).

| Season | Spearman | Kendall | MAE | NDCG@10 | Winner hit | Podium overlap | Races |
|---|---|---|---|---|---|---|---|
| 2018 | 0.548 | 0.415 | 4.033 | 0.848 | 0.476 | 1.762 | 21 |
| 2019 | 0.599 | 0.469 | 3.881 | 0.865 | 0.381 | 1.762 | 21 |
| 2020 | 0.539 | 0.410 | 4.112 | 0.839 | 0.529 | 1.941 | 17 |
| 2021 | 0.642 | 0.522 | 3.468 | 0.865 | 0.364 | 1.864 | 22 |
| 2022 | 0.558 | 0.427 | 3.914 | 0.849 | 0.545 | 1.636 | 22 |
| 2023 | 0.599 | 0.467 | 3.723 | 0.873 | 0.864 | 1.636 | 22 |
| 2024 | 0.671 | 0.521 | 3.464 | 0.893 | 0.375 | 1.667 | 24 |
| 2025 | 0.540 | 0.406 | 4.160 | 0.850 | 0.167 | 2.000 | 24 |
| 2026 | 0.662 | 0.528 | 3.785 | 0.881 | 0.409 | 1.455 | 22 |
| all | 0.597 | 0.464 | 3.829 | 0.864 | 0.451 | 1.744 | 195 |

## previous_race_order

Prediction: everyone finishes where they finished in their last race.

| Season | Spearman | Kendall | MAE | NDCG@10 | Winner hit | Podium overlap | Races |
|---|---|---|---|---|---|---|---|
| 2018 | 0.381 | 0.286 | 4.729 | 0.802 | 0.333 | 1.619 | 21 |
| 2019 | 0.461 | 0.359 | 4.329 | 0.825 | 0.238 | 1.810 | 21 |
| 2020 | 0.385 | 0.286 | 4.712 | 0.799 | 0.412 | 1.529 | 17 |
| 2021 | 0.490 | 0.384 | 4.223 | 0.825 | 0.318 | 1.636 | 22 |
| 2022 | 0.382 | 0.297 | 4.559 | 0.800 | 0.409 | 1.545 | 22 |
| 2023 | 0.428 | 0.309 | 4.523 | 0.836 | 0.727 | 1.591 | 22 |
| 2024 | 0.546 | 0.412 | 4.035 | 0.850 | 0.167 | 1.250 | 24 |
| 2025 | 0.432 | 0.316 | 4.585 | 0.826 | 0.333 | 1.667 | 24 |
| 2026 | 0.504 | 0.381 | 4.570 | 0.840 | 0.318 | 1.500 | 22 |
| all | 0.448 | 0.339 | 4.464 | 0.824 | 0.359 | 1.569 | 195 |
