# Qualifying forecast and practice

Before qualifying, the model gives every driver a chance of pole, of a place in the front three and of a place in the top 10. It is a Plackett-Luce model fitted on the qualifying orders of the earlier races, refitted before every race. One version sees only the earlier races; the other also sees the practice sessions of the weekend (OpenF1, available from 2023). Scored on 46 races of 2025 and 2026.

The ridge penalty and the number of places with their own sharpness were chosen for each model on 2023 and 2024, before the test seasons:

| Model | Ridge | Sharpness places |
|---|---|---|
| Earlier races only | 10 | 12 |
| Earlier races + practice | 10 | 12 |

## Log loss (lower is better)

| Model | Pole | Front three | Top 10 |
|---|---|---|---|
| Everyone equally likely | 0.1918 | 0.4107 | 0.6910 |
| Earlier races only | 0.1368 | 0.2405 | 0.4220 |
| Earlier races + practice | 0.1325 | 0.2304 | 0.4008 |

## Brier score (lower is better)

| Model | Pole | Front three | Top 10 |
|---|---|---|---|
| Everyone equally likely | 0.0455 | 0.1227 | 0.2489 |
| Earlier races only | 0.0404 | 0.0779 | 0.1341 |
| Earlier races + practice | 0.0401 | 0.0741 | 0.1271 |

## Does practice help?

Mean log loss per race, practice minus earlier races only: -0.0116 (90% interval -0.0155 to -0.0077, from resampling the 46 races). Practice lowered the log loss, and the interval does not include zero.

## Limits

- Practice data exists for 91 race weekends from 2023 on; earlier weekends have none and the practice features are missing there.
- Practice laps depend on fuel, tyres and the programme of each team, and a driver's best lap is not corrected for them.
- 46 races is a short test, so small differences are noise; the interval above shows how much.
- The forecast is made after the last practice session; nothing from qualifying itself is used.
