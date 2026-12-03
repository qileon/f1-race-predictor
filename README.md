# F1 Race Predictor

Predicting Formula 1 finishing orders from pre-race information, with proper backtesting and, later, a probabilistic split between driver skill and car performance.

See [docs/design.md](docs/design.md) for the idea and [docs/implementation-plan.md](docs/implementation-plan.md) for the plan.

## Status

- **Data:** race results and qualifying for 2014-2026 from the Jolpica-F1 API, cached locally and built into one table (one row per driver per race).
- **Evaluation:** a leakage-safe harness. A predictor only ever sees earlier races plus the pre-race columns of the race it predicts, and tests check that scrambling the results of the race and everything after it does not change a prediction.
- **Baselines:** three simple predictors scored on 195 races (2018-2026), see [docs/baseline-results.md](docs/baseline-results.md).
- **Next:** a LightGBM ranking model with form, track-history and driver-potential features, see [docs/stage-2-plan.md](docs/stage-2-plan.md).

## Baseline results (2018-2026, 195 races)

| Baseline | Spearman | Mean position error | Winner hit | Podium overlap (of 3) |
|---|---|---|---|---|
| Grid order | 0.623 | 3.5 | 54% | 2.05 |
| Championship order | 0.597 | 3.8 | 45% | 1.74 |
| Previous race order | 0.448 | 4.5 | 36% | 1.57 |

"Everyone finishes where they started" is the bar a model has to beat.

## Setup

```
pip install -e ".[dev]"
python -m pytest
python -m f1predictor.data.build        # download and build the race table
python -m f1predictor.eval.run_baselines
```

Downloaded data is cached outside the repository. Set `F1_DATA_DIR` to choose where.
