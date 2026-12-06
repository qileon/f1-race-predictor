import datetime

from f1predictor import update


def run(monkeypatch, argv):
    calls = []
    from f1predictor import export_site
    from f1predictor.data import build, practice

    monkeypatch.setattr(build, "main", lambda a: calls.append(("build", a)))
    monkeypatch.setattr(practice, "main", lambda a: calls.append(("practice", a)))
    monkeypatch.setattr(export_site, "main", lambda a: calls.append(("export", a)))
    update.main(argv)
    return calls


def test_update_runs_build_practice_and_export_in_order(monkeypatch):
    year = str(datetime.date.today().year)
    calls = run(monkeypatch, [])
    assert [name for name, _ in calls] == ["build", "practice", "export"]
    assert calls[0][1] == ["--first", "2014", "--last", year, "--refresh-last"]
    assert calls[1][1] == ["--last", year]
    assert calls[2][1] == ["--live", "--skip-skill"]


def test_update_can_also_refit_the_pace_model(monkeypatch):
    calls = run(monkeypatch, ["--skill"])
    assert calls[2][1] == ["--live"]
