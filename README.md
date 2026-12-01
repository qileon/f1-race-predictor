# F1 Race Predictor

Predicting Formula 1 finishing orders from pre-race information, with proper backtesting and, later, a probabilistic split between driver skill and car performance.

See [docs/design.md](docs/design.md) for the idea and [docs/implementation-plan.md](docs/implementation-plan.md) for the plan.

## Setup

```
pip install -e ".[dev]"
python -m pytest
```

Downloaded data is cached outside the repository. Set `F1_DATA_DIR` to choose where.
