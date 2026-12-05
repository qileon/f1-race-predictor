import numpy as np
import pandas as pd
import pytest

from f1predictor.models.skill import car_pace, driver_advantage, fit, prepare

# true values of the simulated world; positive = slower
CARS = {"A": 0.0, "B": 0.6, "C": 1.2, "D": 1.8}
SKILL = {"d1": -0.20, "d2": 0.20, "d3": -0.10, "d4": 0.10, "d5": -0.15, "d6": 0.15, "d7": -0.05, "d8": 0.05}
LINEUPS = {
    2023: {"A": ["d1", "d2"], "B": ["d3", "d4"], "C": ["d5", "d6"], "D": ["d7", "d8"]},
    # d2 and d3 swap teams, which links the cars and the drivers together
    2024: {"A": ["d1", "d3"], "B": ["d2", "d4"], "C": ["d5", "d6"], "D": ["d7", "d8"]},
}


def simulated_table(seed=0, races=12):
    rng = np.random.default_rng(seed)
    rows = []
    for season, lineup in LINEUPS.items():
        for round_ in range(1, races + 1):
            for team, drivers in lineup.items():
                weekend = rng.normal(0, 0.08)
                for driver in drivers:
                    gap = CARS[team] + weekend + SKILL[driver] + rng.normal(0, 0.05)
                    rows.append(
                        {
                            "season": season,
                            "round": round_,
                            "driver_id": driver,
                            "constructor_id": team,
                            "qualifying_time": 90.0 * (1 + gap / 100) + 1.0,
                        }
                    )
    return pd.DataFrame(rows)


def test_prepare_indexes_drivers_teams_and_seasons(build_table):
    table = build_table(
        [
            (2023, 1, [{"driver_id": "d_a", "constructor_id": "renault", "grid_position": 1},
                       {"driver_id": "d_b", "constructor_id": "red", "grid_position": 2}]),
            (2024, 1, [{"driver_id": "d_a", "constructor_id": "alpine", "grid_position": 1},
                       {"driver_id": "d_b", "constructor_id": "red", "grid_position": 2}]),
        ]
    )
    data = prepare(table)

    assert data.drivers == ["d_a", "d_b"]
    assert data.teams == ["alpine", "red"]  # renault and alpine are one lineage
    assert data.seasons == [2023, 2024]
    assert len(data.gap) == 4
    assert len(data.weekend_team) == 4  # two teams in two races
    assert data.team_start.tolist() == [0, 0]


def test_gap_is_relative_to_the_pole_and_rows_without_a_time_are_dropped(build_table):
    table = build_table(
        [(2024, 1, [{"driver_id": "d_a", "grid_position": 1, "qualifying_time": 90.0},
                    {"driver_id": "d_b", "grid_position": 2, "qualifying_time": 90.9},
                    {"driver_id": "d_c", "grid_position": 3, "qualifying_time": float("nan")}])]
    )
    data = prepare(table)

    assert data.gap.tolist() == pytest.approx([0.0, 1.0])
    assert data.drivers == ["d_a", "d_b"]


def test_regulation_change_seasons_are_flagged(build_table):
    table = build_table(
        [(season, 1, [{"driver_id": "d_a", "grid_position": 1}]) for season in (2021, 2022, 2023)]
    )
    assert prepare(table).reset.tolist() == [False, True, False]


@pytest.fixture(scope="module")
def recovered():
    data = prepare(simulated_table())
    result = fit(data, num_warmup=300, num_samples=300, num_chains=2, seed=1)
    return data, result


def test_the_fit_is_healthy(recovered):
    _, result = recovered
    assert result.divergences < 15
    assert result.max_r_hat < 1.1


def test_car_pace_recovers_the_order_and_size_of_the_cars(recovered):
    data, result = recovered
    pace = car_pace(result.samples, data)

    for season in LINEUPS:
        rows = pace[pace["season"] == season].set_index("team")
        assert list(rows.sort_values("gap_pct").index) == ["A", "B", "C", "D"]
        for team, true_gap in CARS.items():
            assert rows.loc[team, "gap_pct"] == pytest.approx(true_gap, abs=0.3)
        assert (rows["low"] <= rows["gap_pct"]).all() and (rows["gap_pct"] <= rows["high"]).all()


def test_report_lists_the_teams_drivers_and_checks(recovered):
    from f1predictor.eval.run_skill import format_report

    data, result = recovered
    text = format_report(data, result, "NUTS test settings. ")

    assert text.startswith("# Driver and car skill")
    assert "NUTS test settings." in text
    assert "Divergent transitions" in text
    for name in ("| A |", "| D |", "| d1 |", "| d8 |"):
        assert name in text
    assert "Car or driver?" in text


def test_the_cars_differ_more_than_the_drivers_in_the_simulation(recovered):
    from f1predictor.eval.run_skill import spread_by_season

    data, result = recovered
    spread = spread_by_season(result.samples, data)

    assert (spread["car_spread"] > spread["driver_spread"]).all()


def test_driver_advantage_recovers_who_is_quicker(recovered):
    data, result = recovered
    advantage = driver_advantage(result.samples, data)

    estimated, truth = [], []
    for season, lineup in LINEUPS.items():
        drivers = [d for team in lineup.values() for d in team]
        mean_skill = np.mean([SKILL[d] for d in drivers])
        rows = advantage[advantage["season"] == season].set_index("driver")
        for driver in drivers:
            estimated.append(rows.loc[driver, "advantage_pct"])
            truth.append(mean_skill - SKILL[driver])

    assert np.corrcoef(estimated, truth)[0, 1] > 0.85
