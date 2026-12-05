from f1predictor.eval.probabilities import evaluate_probabilities, grid_rate_probabilities, uniform_probabilities
from f1predictor.eval.run_probabilities import format_report


def test_report_lists_models_scores_and_reliability(build_table):
    rows = []
    for season in (2022, 2023):
        for round_ in range(1, 7):
            rows.append((season, round_, [(f"d{i}", i + 1, i + 1, 0) for i in range(6)]))
    table = build_table(rows)
    results = {
        "Everyone equally likely": evaluate_probabilities(table, uniform_probabilities, [2023]),
        "Grid slot rates": evaluate_probabilities(table, grid_rate_probabilities, [2023]),
    }

    text = format_report(results, best="Grid slot rates", settings="Test settings. ")

    assert text.startswith("# Race probabilities")
    assert "Test settings." in text
    for name in results:
        assert f"| {name} |" in text
    for heading in ("Log loss", "Brier", "Reliability"):
        assert heading in text
    assert "Win" in text and "Podium" in text and "Top 10" in text
