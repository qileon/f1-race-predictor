import numpy as np
import pandas as pd
import pytest

from f1predictor.eval.run_qualifying import bootstrap_difference, format_report, mean_log_loss, race_losses


def frame(p, wins):
    """Two races of two drivers; `p` is the forecast of the driver who is first in qualifying."""
    rows = []
    for round_ in (1, 2):
        for first in (True, False):
            hit = first
            rows.append(
                {
                    "season": 2025, "round": round_, "driver_id": "a" if first else "b",
                    "qualifying_position": 1 if first else 2,
                    "p_win": p if first else 1 - p, "p_podium": 0.9, "p_top10": 0.9,
                    "win": hit, "podium": True, "top10": True,
                }
            )
    return pd.DataFrame(rows)


def test_mean_log_loss_is_lower_for_a_better_forecast():
    assert mean_log_loss(frame(0.9, True)) < mean_log_loss(frame(0.5, True))


def test_race_losses_has_one_value_per_race():
    losses = race_losses(frame(0.7, True))
    assert list(losses.index) == [(2025, 1), (2025, 2)]
    assert losses.iloc[0] == pytest.approx(losses.iloc[1])


def test_bootstrap_difference_of_a_constant_gap():
    first = pd.Series([1.0, 1.0, 1.0, 1.0])
    second = pd.Series([0.5, 0.5, 0.5, 0.5])
    mean, low, high = bootstrap_difference(first, second, draws=200)
    assert mean == pytest.approx(0.5)
    assert low == pytest.approx(0.5) and high == pytest.approx(0.5)


def test_bootstrap_interval_contains_the_mean_for_noisy_gaps():
    rng = np.random.default_rng(1)
    first = pd.Series(rng.normal(0, 1, 40))
    second = pd.Series(np.zeros(40))
    mean, low, high = bootstrap_difference(first, second, draws=500)
    assert low <= mean <= high


def test_report_names_the_models_and_the_verdict():
    results = {
        "Everyone equally likely": frame(0.5, True),
        "Earlier races only": frame(0.6, True),
        "Earlier races + practice": frame(0.8, True),
    }
    run = {"results": results, "chosen": {"Earlier races only": (10.0, 12), "Earlier races + practice": (1.0, 1)}}
    text = format_report(run, weekends_with_practice=96)
    assert "Earlier races + practice" in text
    assert "Pole" in text and "Front three" in text
    assert "90% interval" in text
    assert "96 race weekends" in text
