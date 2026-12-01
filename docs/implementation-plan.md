# F1 Race Predictor Implementation Plan

**Goal:** Build a data pipeline and a leakage-safe evaluation harness with three baselines (Stages 0-1), then a ranking model, a driver/car skill model, race simulation and a write-up (Stages 2-5).

**Architecture:** A `src/`-layout Python package. One tidy table (one row per driver per race) is built from the Jolpica-F1 API and cached on disk. A single iterator (`iter_races`) is the only way evaluation code sees data: it hands out strictly-earlier history, pre-race columns for the current race, and the truth separately. Every predictor is a function `(history, race) -> predicted positions`.

**Tech Stack:** Python 3.12, pandas, numpy, scipy, pyarrow, requests, pytest. Later: scikit-learn, LightGBM, FastF1, NumPyro or PyMC.

**Design:** [design.md](design.md)

## Global Constraints

- Python 3.12; no GPU required; training and sampling finish in minutes, not hours.
- Results from the hybrid era only: seasons 2014 onward. Lap/telemetry data (2018 onward) only if a later stage needs it.
- Free data sources only (Jolpica-F1, FastF1). Raw data is cached locally and never committed.
- Public repo: no personal information, keys or tokens in any file or commit.
- The virtual environment and the data cache live outside the project folder.
- Code, comments, commit messages and README are in English.
- Layout: `src/` (package), `notebooks/` (exploration only), `tests/`, `docs/`. No business logic in notebooks.
- Tests cover data preparation and, above all, time ordering and leakage. No full TDD.
- Prediction time is after qualifying: the grid is known, nothing from the race itself is.

## Review Focus

Inputs and conditions the spec implies but no obvious test would exercise, most likely first:

1. **A race split across API pages.** Results are paged at 100 rows but a race has 20-22 rows, so a page boundary falls mid-race. Expected: one race, all its drivers, no duplicates.
2. **Round 1 of a season.** There are no current-season points yet. Expected: the championship baseline falls back to the previous season's totals, and for 2014 (no previous season) to grid order, deterministically.
3. **Pit-lane starts and missing qualifying times.** Grid `0` means a pit-lane start; a driver can have no qualifying row. Expected: pit-lane starters are treated as starting last, a missing qualifying position is `NA`, nothing crashes.
4. **Drivers never seen before and fields of different size** (rookies, mid-season replacements, 22 cars in 2026). Expected: baselines rank unseen drivers last and never raise.
5. **Interrupted or rate-limited downloads.** Expected: HTTP 429/5xx is retried with backoff, a half-written or unreadable cache file is treated as a miss and refetched, never read as valid data.

Each item is pinned by a test in the task that owns the code (marked "Review Focus N" below).

## File Structure

```
pyproject.toml
README.md
.gitignore
src/f1predictor/
  __init__.py
  config.py              # data_dir(), FIRST_SEASON, FIRST_TEST_SEASON
  schema.py              # column lists for the race table
  data/
    jolpica.py           # JolpicaClient: paged, cached, retried API access
    tables.py            # build_race_table, validate_race_table
    build.py             # CLI: build and save the race table
  eval/
    splits.py            # history_before, pre_race_view, iter_races
    metrics.py           # rank metrics
    baselines.py         # grid_order, championship_order, previous_race_order
    runner.py            # evaluate, summarize
    run_baselines.py     # CLI: evaluate baselines, write docs/baseline-results.md
tests/
  fixtures/              # tiny hand-written Jolpica-shaped JSON
  test_config.py  test_jolpica.py  test_tables.py
  test_splits.py  test_metrics.py  test_baselines.py
  test_leakage.py  test_runner.py
```

Commands below assume the project's virtual environment is activated, so `python` is its interpreter.

## Shared definitions (used by several tasks)

`schema.py` defines:
- `PRE_RACE_COLUMNS = ["season", "round", "race_name", "circuit_id", "date", "driver_id", "constructor_id", "grid_position", "qualifying_position"]`
- `POST_RACE_COLUMNS = ["finish_position", "status", "points"]`
- `RACE_TABLE_COLUMNS = PRE_RACE_COLUMNS + POST_RACE_COLUMNS`
- Dtypes: `season`, `round`, `grid_position`, `finish_position` int; `qualifying_position` nullable `Int64`; `date` datetime64; `points` float; the rest str.

A **predictor** is `Callable[[pd.DataFrame, pd.DataFrame], pd.Series]`: `(history, race) -> scores`, index equal to `race.index`, **lower score = predicted to finish earlier**. `history` has all `RACE_TABLE_COLUMNS` for strictly earlier races; `race` has only `PRE_RACE_COLUMNS` for the current race.

---

## Stage 0: Setup and data

### Task 1: Project skeleton and configuration

**Files:**
- Create: `pyproject.toml`, `README.md`, `.gitignore`, `src/f1predictor/__init__.py`, `src/f1predictor/config.py`, `src/f1predictor/schema.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `config.data_dir() -> Path` (env var `F1_DATA_DIR`, default `Path.home() / ".cache" / "f1-race-predictor" / "data"`, created if missing); `config.FIRST_SEASON = 2014`; `config.FIRST_TEST_SEASON = 2018`; everything in `schema.py` above.

- [ ] **Step 1: Create the environment outside the project folder**
  - Create a virtual environment in a directory outside the project folder (`python -m venv <path>`), activate it, then `python -m pip install -e ".[dev]"` once `pyproject.toml` exists.
  - `pyproject.toml`: package `f1predictor`, `requires-python = ">=3.12,<3.13"`, dependencies `pandas>=3.1`, `numpy>=2.5`, `scipy>=1.18`, `pyarrow>=26`, `requests>=2.34`; extra `dev` = `pytest>=9`; src layout.
  - `.gitignore`: `__pycache__/`, `*.egg-info/`, `.venv/`, `.pytest_cache/`, `/data/` (root only, so `src/f1predictor/data/` stays tracked), `*.parquet`.
- [ ] **Step 2: Write the failing test**
```python
def test_data_dir_respects_env_var(tmp_path, monkeypatch):
    monkeypatch.setenv("F1_DATA_DIR", str(tmp_path / "x"))
    assert data_dir() == tmp_path / "x" and data_dir().is_dir()

def test_default_data_dir_is_outside_repo(monkeypatch):
    monkeypatch.delenv("F1_DATA_DIR", raising=False)
    repo_root = Path(__file__).resolve().parents[1]
    assert repo_root not in data_dir().resolve().parents
```
- [ ] **Step 3: Run** `python -m pytest tests/test_config.py -v`. Expected: FAIL (module missing).
- [ ] **Step 4: Implement** `config.py` and `schema.py` as defined above.
- [ ] **Step 5: Run** the same command. Expected: PASS.
- [ ] **Step 6: README** with a three-line description, setup commands and the test command. Commit: `Add project skeleton and configuration`.

### Task 2: Jolpica client with cache, paging and retries

**Files:**
- Create: `src/f1predictor/data/__init__.py`, `src/f1predictor/data/jolpica.py`, `tests/test_jolpica.py`

**Interfaces:**
- Consumes: `config.data_dir()`.
- Produces: `class JolpicaClient(cache_dir: Path, fetch: Callable[[str, dict], dict] | None = None, sleep: Callable[[float], None] = time.sleep, min_interval: float = 0.3, max_retries: int = 5)` with `races(season: int, kind: Literal["results", "qualifying"], refresh: bool = False) -> list[dict]`. Returns the merged list of race dicts for the season, each with its full `"Results"` or `"QualifyingResults"` list. `class JolpicaHTTPError(Exception)` with `status_code: int`.

- [ ] **Step 1: Write the failing tests** (fake `fetch` serving fixture pages; fake `sleep` recording calls):
```python
def test_race_split_across_pages_is_merged():           # Review Focus 1
    # page 1: round 1 (3 of 4 rows); page 2: rest of round 1 + round 2
    races = client.races(2024, "results")
    assert [r["round"] for r in races] == ["1", "2"]
    assert len(races[0]["Results"]) == 4

def test_second_call_hits_cache(): ...                  # fetch call count unchanged; refresh=True refetches
def test_429_and_5xx_are_retried_with_backoff():        # Review Focus 5
    # fetch raises JolpicaHTTPError(429) twice then succeeds
    assert sleep_calls == sorted(sleep_calls) and len(sleep_calls) >= 2
def test_gives_up_after_max_retries(): ...              # raises JolpicaHTTPError
def test_unreadable_cache_file_is_refetched(tmp_path):  # Review Focus 5
    # write "{not json" to the cache path, call races(), expect a fetch and valid output
def test_cache_write_is_atomic(): ...                   # no *.tmp file left after success
```
- [ ] **Step 2: Run** `python -m pytest tests/test_jolpica.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** against `https://api.jolpi.ca/ergast/f1/{season}/{kind}.json` with `limit=100` and `offset` paging until `offset + limit >= total`. Merge rows of the same `round` across pages. Cache one JSON file per season and kind under `cache_dir/jolpica/`, written to a temp file then `os.replace`d. The default `fetch` uses `requests`, sets `response.encoding = "utf-8"`, raises `JolpicaHTTPError` on non-200 and enforces `min_interval` between calls. Retry only on 429 and 5xx with exponential backoff.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `Add Jolpica API client with caching and retries`.

### Task 3: Race table builder

**Files:**
- Create: `src/f1predictor/data/tables.py`, `tests/fixtures/results_sample.json`, `tests/fixtures/qualifying_sample.json`, `tests/test_tables.py`

**Interfaces:**
- Consumes: `JolpicaClient.races(...)` output shape; `schema.RACE_TABLE_COLUMNS`.
- Produces: `build_race_table(results: list[dict], qualifying: list[dict]) -> pd.DataFrame` with exactly `RACE_TABLE_COLUMNS`, sorted by `season, round, finish_position`; `validate_race_table(df: pd.DataFrame) -> None` raising `ValueError`.

- [ ] **Step 1: Write the fixtures** (two rounds of one season, four drivers: one retired, one pit-lane start with `"grid": "0"`, one with no qualifying row).
- [ ] **Step 2: Write the failing tests:**
```python
def test_schema_and_order():
    assert list(df.columns) == RACE_TABLE_COLUMNS
    assert df.dtypes["qualifying_position"] == "Int64"

def test_finish_position_comes_from_position_not_position_text():   # retired driver still has an int position
    assert df.loc[retired, "finish_position"] == 4

def test_pit_lane_start_is_treated_as_starting_last():              # Review Focus 3
    assert df.loc[pit_lane, "grid_position"] == 4        # field size of that race

def test_missing_qualifying_row_is_na():                            # Review Focus 3
    assert pd.isna(df.loc[no_quali, "qualifying_position"])

def test_validate_rejects_duplicate_driver_in_race(): ...
def test_validate_rejects_non_permutation_finish_positions(): ...
```
- [ ] **Step 3: Run** `python -m pytest tests/test_tables.py -v`. Expected: FAIL.
- [ ] **Step 4: Implement.** Join qualifying onto results on `(season, round, driver_id)` (left join). Drop names; `driver_id` is the key (the API's name fields arrive with broken accents). `validate_race_table` checks: unique `(season, round, driver_id)`, and per race `finish_position` is exactly `1..n`.
- [ ] **Step 5: Run** the same command. Expected: PASS.
- [ ] **Step 6: Commit** `Add race table builder and validation`.

### Task 4: Build command and real-data check

**Files:**
- Create: `src/f1predictor/data/build.py`, `tests/test_build.py`

**Interfaces:**
- Consumes: `JolpicaClient`, `build_race_table`, `validate_race_table`, `config`.
- Produces: `build(first: int, last: int, client: JolpicaClient, out: Path) -> pd.DataFrame` (validates, writes parquet, returns the table); `load_race_table(path: Path | None = None) -> pd.DataFrame` (default path `data_dir() / "race_table.parquet"`); CLI `python -m f1predictor.data.build --first 2014 --last 2026 [--refresh]`.

- [ ] **Step 1: Write the failing test:** with a fake client, `build(2024, 2024, ...)` writes a parquet file and `load_race_table(path)` returns a frame equal to the returned one (dtypes included).
- [ ] **Step 2: Run** `python -m pytest tests/test_build.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Seasons are fetched one by one; a failure names the season.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Real run (needs network, a few minutes):** `python -m f1predictor.data.build --first 2014 --last 2026`. Expected: no exception, and rows per season match the API totals: 2014: 407 rows / 19 rounds, 2022: 440 / 22, 2025: 479 / 24, 2026: 484 / 22 (the schedule lists 23 rounds, but one has no results).
- [ ] **Step 6: Commit** `Add data build command` (the parquet file stays untracked).

---

## Stage 1: Baselines and evaluation harness

### Task 5: Time-aware splitting (the leakage choke point)

**Files:**
- Create: `src/f1predictor/eval/__init__.py`, `src/f1predictor/eval/splits.py`, `tests/test_splits.py`

**Interfaces:**
- Consumes: `schema` lists.
- Produces: `history_before(table, season: int, round: int) -> pd.DataFrame`; `pre_race_view(race_rows: pd.DataFrame) -> pd.DataFrame` (only `PRE_RACE_COLUMNS`); `iter_races(table, test_seasons: Sequence[int]) -> Iterator[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]` yielding `(history, race, truth)` in chronological order, where `race = pre_race_view(rows)` and `truth = rows[["driver_id", "finish_position", "points"]]` aligned to `race.index`.

- [ ] **Step 1: Write the failing tests:**
```python
def test_history_is_strictly_earlier():
    h = history_before(table, 2024, 5)
    assert ((h.season < 2024) | ((h.season == 2024) & (h["round"] < 5))).all()

def test_iter_races_race_has_no_post_race_columns():
    for history, race, truth in iter_races(table, [2024]):
        assert list(race.columns) == PRE_RACE_COLUMNS

def test_iter_races_is_chronological_and_covers_all_rounds(): ...
```
- [ ] **Step 2: Run** `python -m pytest tests/test_splits.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** with a synthetic multi-season table fixture built in the test file.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `Add time-aware race iterator`.

### Task 6: Metrics

**Files:**
- Create: `src/f1predictor/eval/metrics.py`, `tests/test_metrics.py`

**Interfaces:**
- Produces (all take `pred_pos` and `true_pos` as 1-D arrays of finishing positions, 1 = best, predicted positions already de-tied): `spearman(...) -> float`, `kendall(...) -> float`, `mean_abs_position_error(...) -> float`, `ndcg(pred_pos, true_pos, k: int = 10) -> float` (relevance = `n - true_pos + 1`), `winner_hit(...) -> bool`, `podium_overlap(...) -> int` (0 to 3).

- [ ] **Step 1: Write the failing tests:** identical orders give `spearman == 1.0`, `kendall == 1.0`, `mae == 0.0`, `ndcg == 1.0`, `winner_hit is True`, `podium_overlap == 3`; fully reversed order of 4 gives `spearman == -1.0` and `kendall == -1.0`; predicted `[2, 1, 3, 4]` vs true `[1, 2, 3, 4]` gives `mae == 0.5`, `winner_hit is False`, `podium_overlap == 3`.
- [ ] **Step 2: Run** `python -m pytest tests/test_metrics.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** using `scipy.stats.spearmanr` and `kendalltau`.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `Add ranking metrics`.

### Task 7: Baselines

**Files:**
- Create: `src/f1predictor/eval/baselines.py`, `tests/test_baselines.py`, `tests/test_leakage.py`

**Interfaces:**
- Consumes: the predictor contract above.
- Produces: `grid_order(history, race) -> pd.Series` (score = `grid_position`); `championship_order(history, race) -> pd.Series` (score = negated points: current-season points before this race; if the current season has no earlier race, the previous season's total points; unseen driver = 0); `previous_race_order(history, race) -> pd.Series` (score = driver's `finish_position` in the most recent earlier race he took part in; unseen driver = field size + 1).

- [ ] **Step 1: Write the failing tests:**
```python
def test_grid_order_scores_equal_grid_position(): ...
def test_championship_order_uses_current_season_points(): ...
def test_championship_round_one_falls_back_to_previous_season():   # Review Focus 2
def test_championship_first_ever_race_ties_everyone():              # 2014 round 1: all scores equal
def test_previous_race_order_unseen_driver_ranked_last():           # Review Focus 4
def test_baselines_handle_field_size_change_without_error():        # Review Focus 4
```
`tests/test_leakage.py`, for each baseline: pick a race, scramble `finish_position`, `points` and `status` of every row at or after it in a copy of the table, run the predictor through `iter_races` and assert the predictions for that race are identical to the unscrambled run.
- [ ] **Step 2: Run** `python -m pytest tests/test_baselines.py tests/test_leakage.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Ties are left in the score; the runner breaks them.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `Add baseline predictors and leakage tests`.

### Task 8: Evaluation runner and baseline results

**Files:**
- Create: `src/f1predictor/eval/runner.py`, `src/f1predictor/eval/run_baselines.py`, `tests/test_runner.py`, `docs/baseline-results.md` (generated)

**Interfaces:**
- Consumes: `iter_races`, metrics, baselines, `load_race_table`.
- Produces: `evaluate(table, predictor, test_seasons) -> pd.DataFrame` with one row per race and columns `season, round, spearman, kendall, mae, ndcg10, winner_hit, podium_overlap`; `summarize(per_race: pd.DataFrame) -> pd.DataFrame` (mean per season plus an `all` row); CLI `python -m f1predictor.eval.run_baselines` evaluating all three baselines on seasons `FIRST_TEST_SEASON` to the last season in the table and writing a Markdown table to `docs/baseline-results.md`.

- [ ] **Step 1: Write the failing tests:**
```python
def test_scores_are_converted_to_unique_positions_with_deterministic_ties():
    # a predictor returning all-equal scores: positions are 1..n, ordered by grid_position then driver_id
def test_evaluate_runs_grid_baseline_on_synthetic_table():
    assert set(per_race.columns) == {"season","round","spearman","kendall","mae","ndcg10","winner_hit","podium_overlap"}
def test_summarize_has_one_row_per_season_plus_all(): ...
```
- [ ] **Step 2: Run** `python -m pytest tests/test_runner.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Convert scores to positions with ties broken by `grid_position`, then `driver_id`, before calling metrics.
- [ ] **Step 4: Run** the full suite: `python -m pytest -v`. Expected: all PASS.
- [ ] **Step 5: Real run:** `python -m f1predictor.eval.run_baselines`. Expected: three result tables printed and written to `docs/baseline-results.md`; sanity check that `grid_order` scores a higher mean Spearman than `championship_order` in most seasons. If not, investigate before committing.
- [ ] **Step 6: Commit** `Add evaluation runner and baseline results`, then push.

---

## Stages 2-5 (outline, detailed when reached)

**Stage 2: Ranking model.** Add scikit-learn and LightGBM. Features computed only from `history` and `race` (rolling driver and constructor form, circuit history, experience, qualifying gap to pole); a feature function per concept with its own leakage test. LightGBM `lambdarank`, refit once per season boundary via `iter_races`. Report against the Stage 1 baselines with the same runner. Optional: weather via FastF1.

**Stage 3: Skill decomposition.** Choose NumPyro or PyMC. Hierarchical model of finishing performance with driver, constructor and driver-within-constructor effects (teammate comparison identifies driver skill), era effects for the 2022 and 2026 regulation changes. Check it fits in minutes on a regular machine; simplify if not. Posterior summaries of driver vs car effects as a result in their own right.

**Stage 4: Simulation and probabilities.** Sample finishing orders from the fitted model; derive P(win), P(podium), P(top 10); score with log loss and Brier; calibration curves compared against Stage 2 scores converted to probabilities.

**Stage 5: Write-up.** README with method, results tables, plots and an explicit limitations section (regime changes, noise, what did not work).
