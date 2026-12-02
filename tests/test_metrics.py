import math

import numpy as np
import pytest

from f1predictor.eval.metrics import (
    kendall,
    mean_abs_position_error,
    ndcg,
    podium_overlap,
    spearman,
    winner_hit,
)

TRUE = [1, 2, 3, 4]


def test_identical_orders_score_perfectly():
    assert spearman(TRUE, TRUE) == pytest.approx(1.0)
    assert kendall(TRUE, TRUE) == pytest.approx(1.0)
    assert mean_abs_position_error(TRUE, TRUE) == 0.0
    assert ndcg(TRUE, TRUE) == pytest.approx(1.0)
    assert winner_hit(TRUE, TRUE) is True
    assert podium_overlap(TRUE, TRUE) == 3


def test_fully_reversed_order():
    reversed_ = [4, 3, 2, 1]
    assert spearman(reversed_, TRUE) == pytest.approx(-1.0)
    assert kendall(reversed_, TRUE) == pytest.approx(-1.0)
    assert mean_abs_position_error(reversed_, TRUE) == 2.0
    assert winner_hit(reversed_, TRUE) is False
    assert podium_overlap(reversed_, TRUE) == 2


def test_top_two_swapped():
    swapped = [2, 1, 3, 4]
    assert mean_abs_position_error(swapped, TRUE) == 0.5
    assert winner_hit(swapped, TRUE) is False
    assert podium_overlap(swapped, TRUE) == 3
    assert ndcg(swapped, TRUE) == pytest.approx(0.9496, abs=1e-3)


def test_ndcg_respects_the_cutoff():
    assert ndcg(TRUE, TRUE, k=1) == pytest.approx(1.0)
    # predicted winner is the true runner-up, whose relevance is 3 of a possible 4
    assert ndcg([2, 1, 3, 4], TRUE, k=1) == pytest.approx(0.75)


def test_metrics_do_not_depend_on_row_order():
    pred = [3, 1, 4, 2]
    true = [2, 1, 3, 4]
    order = [2, 0, 3, 1]
    for metric in (spearman, kendall, mean_abs_position_error, ndcg):
        assert metric(np.array(pred)[order], np.array(true)[order]) == pytest.approx(
            metric(pred, true)
        )


def test_constant_predictions_give_nan_correlation_not_a_crash():
    assert math.isnan(spearman([1, 1, 1, 1], TRUE))
    assert math.isnan(kendall([1, 1, 1, 1], TRUE))


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError):
        spearman([1, 2, 3], TRUE)
