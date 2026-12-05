# Driver and car skill

A hierarchical Bayesian model of the qualifying lap time. For every driver and race it takes the gap to the pole sitter in percent of the pole lap time and splits it into a car part and a driver part. Two drivers in the same car share the car part, so the difference between them tells the drivers apart, and drivers who change team link the cars together. The model and its assumptions are described in `src/f1predictor/models/skill.py`.

All numbers are in percent of a lap (1% is about 0.9 seconds on a 90-second lap). Intervals are 90% credible intervals of the posterior. The data is the best of the Q1, Q2 and Q3 times of 5466 qualifying results from 2014 to 2026.

## Fit checks

NUTS, 4 chains of 500 warm-up and 500 sampling draws. Divergent transitions: 0. Largest R-hat of the hyperparameters: 1.021 (close to 1 is good). Smallest effective sample size: 270.

## Car or driver?

Spread of the cars and spread of the drivers in each season: the standard deviation, over the teams or drivers of that season, of the car level or the driver skill.

| Season | Car spread (%) | Driver spread (%) | Cars / drivers |
|---|---|---|---|
| 2014 | 1.45 | 0.28 | 5.1 |
| 2015 | 1.47 | 0.31 | 4.7 |
| 2016 | 1.02 | 0.28 | 3.6 |
| 2017 | 1.10 | 0.31 | 3.6 |
| 2018 | 1.01 | 0.29 | 3.5 |
| 2019 | 1.01 | 0.29 | 3.4 |
| 2020 | 0.81 | 0.30 | 2.7 |
| 2021 | 0.72 | 0.40 | 1.8 |
| 2022 | 0.66 | 0.33 | 2.0 |
| 2023 | 0.40 | 0.34 | 1.2 |
| 2024 | 0.43 | 0.33 | 1.3 |
| 2025 | 0.44 | 0.30 | 1.5 |
| 2026 | 1.26 | 0.30 | 4.2 |

The cars differ most compared with the drivers in 2014 (5.1 times) and least in 2023 (1.2 times). The cars differ more than the drivers in every season, but how much more depends on how close the regulations have squeezed the field. A season right after a regulation change, like the latest one, starts with a wide spread of cars.

## Car pace by season

Gap of each team's car to the season's quickest car (0.00 is the quickest). Teams that were renamed are kept as one lineage: alpine includes Lotus and Renault, aston_martin includes Force India and Racing Point, rb includes Toro Rosso and AlphaTauri, sauber includes Alfa Romeo and Audi.

| Team | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mercedes | 0.00 | 0.00 | 0.00 | 0.12 | 0.18 | 0.02 | 0.00 | 0.00 | 0.68 | 0.23 | 0.18 | 0.29 | 0.01 |
| ferrari | 1.08 | 0.53 | 0.50 | 0.07 | 0.04 | 0.24 | 1.51 | 0.83 | 0.03 | 0.12 | 0.23 | 0.48 | 0.42 |
| mclaren | 1.32 | 2.55 | 2.05 | 2.28 | 2.65 | 1.62 | 1.44 | 0.88 | 1.29 | 0.61 | 0.10 | 0.03 | 0.55 |
| red_bull | 0.99 | 1.28 | 0.92 | 1.08 | 1.07 | 0.82 | 1.02 | 0.46 | 0.20 | 0.11 | 0.30 | 0.64 | 0.66 |
| rb | 1.84 | 1.96 | 2.14 | 2.63 | 2.51 | 1.84 | 1.45 | 0.81 | 1.43 | 0.94 | 0.67 | 0.65 | 1.16 |
| alpine | 2.65 | 1.70 | 2.59 | 2.19 | 2.17 | 1.77 | 1.44 | 1.29 | 1.10 | 0.71 | 1.06 | 1.21 | 1.36 |
| sauber | 2.68 | 2.22 | 2.97 | 3.65 | 2.63 | 1.85 | 2.68 | 1.85 | 1.42 | 1.09 | 1.37 | 1.36 | 1.65 |
| haas |  |  | 2.28 | 2.65 | 1.77 | 1.68 | 2.57 | 2.57 | 1.55 | 1.11 | 0.93 | 1.21 | 2.19 |
| williams | 0.96 | 1.18 | 1.72 | 2.53 | 3.08 | 3.75 | 2.55 | 1.67 | 2.17 | 0.98 | 0.90 | 0.93 | 2.61 |
| aston_martin | 2.05 | 1.80 | 1.69 | 1.99 | 2.07 | 2.02 | 1.07 | 1.20 | 1.76 | 0.63 | 0.68 | 0.97 | 3.69 |
| cadillac |  |  |  |  |  |  |  |  |  |  |  |  | 3.88 |
| caterham | 4.91 |  |  |  |  |  |  |  |  |  |  |  |  |
| manor | 4.49 | 5.68 | 3.55 |  |  |  |  |  |  |  |  |  |  |

## Car ranking in 2026

| # | Team | Gap (%) | 90% interval |
|---|---|---|---|
| 1 | mercedes | 0.01 | 0.00 to 0.10 |
| 2 | ferrari | 0.42 | 0.00 to 0.86 |
| 3 | mclaren | 0.55 | 0.05 to 1.05 |
| 4 | red_bull | 0.66 | 0.22 to 1.12 |
| 5 | rb | 1.16 | 0.70 to 1.65 |
| 6 | alpine | 1.36 | 0.90 to 1.86 |
| 7 | sauber | 1.65 | 1.15 to 2.17 |
| 8 | haas | 2.19 | 1.73 to 2.66 |
| 9 | williams | 2.61 | 2.18 to 3.07 |
| 10 | aston_martin | 3.69 | 3.17 to 4.22 |
| 11 | cadillac | 3.88 | 3.40 to 4.36 |

## Driver advantage in 2026

Advantage over the average driver of the season in the same car, in percent of a lap (positive is quicker).

| # | Driver | Advantage (%) | 90% interval |
|---|---|---|---|
| 1 | max_verstappen | +0.55 | +0.33 to +0.78 |
| 2 | norris | +0.32 | +0.00 to +0.66 |
| 3 | sainz | +0.25 | +0.00 to +0.51 |
| 4 | leclerc | +0.22 | -0.03 to +0.48 |
| 5 | piastri | +0.18 | -0.15 to +0.51 |
| 6 | hadjar | +0.16 | -0.08 to +0.41 |
| 7 | alonso | +0.16 | -0.16 to +0.48 |
| 8 | gasly | +0.14 | -0.11 to +0.39 |
| 9 | hamilton | +0.13 | -0.11 to +0.39 |
| 10 | bearman | +0.10 | -0.17 to +0.37 |
| 11 | russell | +0.10 | -0.20 to +0.39 |
| 12 | hulkenberg | +0.08 | -0.22 to +0.38 |
| 13 | bortoleto | +0.04 | -0.27 to +0.36 |
| 14 | antonelli | +0.00 | -0.31 to +0.31 |
| 15 | perez | +0.00 | -0.27 to +0.27 |
| 16 | albon | -0.05 | -0.28 to +0.21 |
| 17 | arvid_lindblad | -0.07 | -0.36 to +0.23 |
| 18 | bottas | -0.12 | -0.41 to +0.16 |
| 19 | ocon | -0.16 | -0.42 to +0.09 |
| 20 | lawson | -0.19 | -0.44 to +0.06 |
| 21 | tsunoda | -0.31 | -0.58 to -0.05 |
| 22 | colapinto | -0.35 | -0.61 to -0.09 |
| 23 | rafael_camara | -0.36 | -0.90 to +0.14 |
| 24 | stroll | -0.42 | -0.72 to -0.10 |
| 25 | ryo_hirakawa | -0.42 | -0.87 to +0.06 |

## Driver advantage in 2025

| # | Driver | Advantage (%) | 90% interval |
|---|---|---|---|
| 1 | max_verstappen | +0.62 | +0.41 to +0.83 |
| 2 | norris | +0.29 | -0.00 to +0.58 |
| 3 | leclerc | +0.24 | +0.02 to +0.47 |
| 4 | sainz | +0.21 | -0.01 to +0.42 |
| 5 | alonso | +0.16 | -0.12 to +0.45 |
| 6 | russell | +0.16 | -0.11 to +0.42 |
| 7 | piastri | +0.15 | -0.14 to +0.45 |
| 8 | gasly | +0.10 | -0.10 to +0.31 |
| 9 | hadjar | +0.06 | -0.19 to +0.30 |
| 10 | bearman | +0.05 | -0.19 to +0.30 |
| 11 | hulkenberg | +0.04 | -0.24 to +0.30 |
| 12 | hamilton | +0.04 | -0.19 to +0.26 |
| 13 | bortoleto | +0.02 | -0.28 to +0.31 |
| 14 | albon | -0.05 | -0.26 to +0.17 |
| 15 | antonelli | -0.13 | -0.41 to +0.16 |
| 16 | ocon | -0.19 | -0.41 to +0.03 |
| 17 | tsunoda | -0.28 | -0.49 to -0.07 |
| 18 | lawson | -0.30 | -0.54 to -0.06 |
| 19 | doohan | -0.37 | -0.70 to -0.02 |
| 20 | colapinto | -0.38 | -0.62 to -0.14 |
| 21 | stroll | -0.44 | -0.71 to -0.16 |

## Over a career (2014-2026)

Drivers with at least 40 qualifying results. The average of the season values, weighted by the number of qualifyings.

Quickest:

| Driver | Seasons | Qualifyings | Advantage (%) |
|---|---|---|---|
| max_verstappen | 12 | 248 | +0.58 |
| norris | 8 | 172 | +0.37 |
| leclerc | 9 | 193 | +0.32 |
| sainz | 12 | 248 | +0.25 |
| hamilton | 13 | 268 | +0.21 |
| rosberg | 3 | 59 | +0.21 |
| massa | 4 | 78 | +0.20 |
| hulkenberg | 12 | 216 | +0.17 |
| alonso | 11 | 229 | +0.17 |
| piastri | 4 | 90 | +0.16 |

Slowest:

| Driver | Seasons | Qualifyings | Advantage (%) |
|---|---|---|---|
| latifi | 3 | 61 | -0.61 |
| zhou | 3 | 67 | -0.43 |
| stroll | 10 | 204 | -0.37 |
| colapinto | 3 | 48 | -0.35 |
| vandoorne | 3 | 42 | -0.34 |
| ericsson | 5 | 95 | -0.30 |
| mick_schumacher | 2 | 42 | -0.27 |
| lawson | 4 | 54 | -0.25 |
| tsunoda | 6 | 112 | -0.20 |
| raikkonen | 8 | 157 | -0.19 |

## Limits

- A driver knocked out in Q1 has his best time from Q1, set in slower track conditions than Q3, so his gap is a little overstated.
- Qualifying pace is not race pace. A driver who is quick over one lap and poor at looking after tyres looks better here than in the race.
- Drivers who always sat next to the same teammate are separated from the car only through that teammate. Their intervals are wide and their rank should not be over-read.
- The model says who is quick, not why.
