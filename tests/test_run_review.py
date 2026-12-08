from f1predictor.eval.run_review import big_misses, hit_rates


def entry(finish, grid, p_win, p_podium, p_top10, expected, **facts):
    return {"finish": finish, "grid": grid, "p_win": p_win, "p_podium": p_podium, "p_top10": p_top10,
            "expected_finish": expected, **facts}


def race(*drivers, **extra):
    return {"drivers": list(drivers), **extra}


def test_hit_rates_compare_the_forecast_with_the_grid():
    # the favourite wins from second on the grid, so pole does not
    drivers = [
        entry(1, 2, 0.6, 0.9, 1.0, 1.5),
        entry(2, 1, 0.3, 0.8, 1.0, 2.0),
        entry(4, 3, 0.1, 0.7, 1.0, 3.0),
        entry(3, 4, 0.0, 0.2, 0.9, 4.0),
    ]

    result = hit_rates([race(*drivers)])

    assert result["races"] == 1
    assert result["winner"] == {"forecast": 1.0, "grid": 0.0}
    assert result["podium"] == {"forecast": 2.0, "grid": 2.0}


def test_upcoming_races_are_not_counted():
    assert hit_rates([race(entry(None, 1, 1.0, 1.0, 1.0, 1.0), upcoming=True)])["races"] == 0


def test_big_misses_are_sorted_by_what_is_on_record():
    # expected order is the list order; the first finishes last and retired
    drivers = [
        entry(7, 1, 0.5, 0.9, 1.0, 1.0, out="Retired"),
        entry(1, 7, 0.2, 0.8, 1.0, 2.0),
        entry(2, 3, 0.1, 0.7, 1.0, 3.0),
        entry(3, 4, 0.1, 0.2, 0.9, 4.0),
        entry(4, 5, 0.1, 0.2, 0.9, 5.0),
        entry(5, 6, 0.0, 0.1, 0.9, 6.0),
        entry(6, 2, 0.0, 0.1, 0.9, 7.0, penalties=["5 s penalty"]),
    ]

    result = big_misses([race(*drivers)], places=5)

    assert result == {
        "cases": 7,
        "misses": 1,
        "worse": {"cases": 1, "retired": 1, "penalty or grid drop": 0, "nothing on record": 0},
        "better": {"cases": 0, "retired": 0, "penalty or grid drop": 0, "nothing on record": 0},
    }
