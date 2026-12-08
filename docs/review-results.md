# How often the forecasts were right

The forecasts shown on the website, 196 races from 2018 to 2026. Each was made from earlier races and that weekend's qualifying only. The grid column is the simplest guess there is: everyone finishes where they start. Written by `python -m f1predictor.eval.run_review`.

## Hits per season

| Season | Races | Winner: forecast | Winner: grid | Podium (of 3): forecast | Podium: grid | Top 10: forecast | Top 10: grid |
|---|---|---|---|---|---|---|---|
| 2018 | 21 | 52% | 48% | 1.95 | 2.10 | 7.57 | 7.43 |
| 2019 | 21 | 38% | 38% | 2.10 | 2.29 | 7.43 | 7.43 |
| 2020 | 17 | 59% | 59% | 2.12 | 2.06 | 7.65 | 7.47 |
| 2021 | 22 | 59% | 50% | 2.05 | 2.09 | 7.95 | 7.82 |
| 2022 | 22 | 36% | 45% | 1.86 | 1.91 | 7.55 | 7.27 |
| 2023 | 22 | 86% | 64% | 1.91 | 1.91 | 7.86 | 7.36 |
| 2024 | 24 | 50% | 46% | 1.96 | 2.00 | 8.42 | 8.38 |
| 2025 | 24 | 46% | 67% | 2.21 | 2.25 | 7.58 | 7.79 |
| 2026 | 23 | 57% | 65% | 1.83 | 1.78 | 7.74 | 7.57 |
| All | 196 | 54% | 54% | 1.99 | 2.04 | 7.76 | 7.63 |

## What was on record for the big misses (2023 on)

A big miss is a driver finishing at least 5 places away from where the forecast ranked them: 470 of 1904 cases (25%). Penalties are recorded from 2023, which is why only those seasons are counted. A record of something happening is not proof that it caused the miss.

| | Cases | Retired | Penalty or grid drop | Nothing on record |
|---|---|---|---|---|
| Finished lower than expected | 229 | 67% | 10% | 23% |
| Finished higher than expected | 241 | 0% | 17% | 83% |
