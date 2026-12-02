# Stage 2 Plan: Ranking Model

**Goal:** Train a LightGBM ranking model on pre-race features (including driver potential and track history), measure it against the Stage 1 baselines with the same harness, and test whether per-driver models help.

**Architecture:** Features are pure functions of `(history, race)`, the same contract the baselines use, so they cannot see the race they describe. Four feature groups (`current`, `form`, `track`, `career`) are computed per race and joined into a feature table. A `RankerPredictor` refits at each season boundary on all earlier races and plugs into the existing `evaluate` runner.

**Tech Stack:** Adds LightGBM and scikit-learn to the Stage 1 stack.

**Design:** [design.md](design.md) · **Earlier stages:** [implementation-plan.md](implementation-plan.md)

## Global Constraints

Everything in the Global Constraints of [implementation-plan.md](implementation-plan.md) still applies. In addition:

- A feature is `NaN` when it is undefined (no history, no teammate, no birth date), never `0`. LightGBM handles `NaN`.
- Hyperparameters are fixed before looking at results and are not tuned on test seasons. If tuning is wanted, tune on 2018-2021 only and report 2022-2026 untouched.
- Training is deterministic: fixed seed, single thread.
- No bookmaker odds or press expectations: they are not in the free data sources. Driver "potential" is represented by age, experience, trajectory and performance relative to the car.

## Review Focus

1. **Rookies and first visits.** No earlier races, no earlier start at the circuit, new constructor: features are `NaN`, `is_rookie` is true, nothing crashes.
2. **No teammate in the race** (single-car entry, mid-season replacement): teammate-based features are `NaN`.
3. **Missing birth date:** `driver_age` is `NaN`; age is measured at the race date, not today.
4. **A driver who changed team:** team-form features describe the *current* constructor's recent results, not the old one's.
5. **Leakage through the model itself:** scrambling every result at or after a race must not change the prediction for that race, features and refit included.

## Shared definitions

- `gain = grid_position - finish_position` (positive: places gained).
- `dnf`: `status` is none of `"Finished"`, `"Lapped"`, or starting with `"+"` (for example `"+1 Lap"`).
- Driver windows are over the driver's own previous starts, across seasons. Team windows are over the constructor's previous race weekends, averaging its cars within a weekend.
- Teammate: another driver of the same constructor in the same race.

**Feature groups and columns:**

| Group | Columns |
|---|---|
| `current` | `grid_position`, `qualifying_position`, `field_size`, `grid_vs_teammate` (own grid minus mean teammate grid) |
| `form` | `driver_avg_finish_5`, `driver_avg_gain_5`, `driver_dnf_rate_10`, `team_avg_finish_5`, `team_avg_gain_5`, `team_dnf_rate_10` (cars with a DNF / car-races), `points_before_race`, `championship_rank` |
| `track` | `driver_circuit_avg_finish`, `driver_circuit_avg_gain`, `driver_circuit_starts`, `team_circuit_avg_finish` |
| `career` | `driver_age`, `driver_starts`, `is_rookie`, `driver_form_trend` (mean finish of last 3 starts minus mean of the 7 before; negative means improving; `NaN` below 6 starts), `driver_vs_teammate_10` (mean of teammate finish minus own finish over the last 10 shared races; positive means beating the teammate), `races_with_team` |

`points_before_race` equals the negation of `championship_order`'s score (current-season points, previous-season fallback); `championship_rank` ranks the drivers of the race by it (1 = most points, ties share the lowest rank).

---

### Task 9: Driver birth date in the race table

**Files:**
- Modify: `src/f1predictor/schema.py`, `src/f1predictor/data/tables.py`, `tests/fixtures/results_sample.json`, `tests/conftest.py`, `tests/test_splits.py`, `tests/test_tables.py`

**Interfaces:**
- Produces: a pre-race column `driver_birth_date` (`datetime64[ns]`, `NaT` if unknown), placed after `driver_id` in `PRE_RACE_COLUMNS`, `RACE_TABLE_COLUMNS` and `RACE_TABLE_DTYPES`. `build_race_table` fills it from `Driver.dateOfBirth`.

- [ ] **Step 1: Write the failing tests** in `tests/test_tables.py`: `test_birth_date_is_read_from_the_driver` (`d_a` has `dateOfBirth` `"1997-09-30"` in the fixture, expects `pd.Timestamp("1997-09-30")`) and `test_missing_birth_date_is_nat` (remove it for `d_c`; expects `pd.isna`).
- [ ] **Step 2: Run** `python -m pytest tests/test_tables.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Add the column to the schema constants and to `build_race_table` (`row["Driver"].get("dateOfBirth")`, parsed with `errors="coerce"`). Update the other tests' table builders (`conftest.py`, `test_splits.make_table`) to include a fixed birth date.
- [ ] **Step 4: Rebuild the real table** from the cached raw data: `python -m f1predictor.data.build`. Expected: no network use, the same 5589 rows, and `driver_birth_date` has no `NaT`.
- [ ] **Step 5: Run the full suite.** Expected: all PASS. Commit `Add driver birth date to the race table`.

### Task 10: Feature infrastructure and the `current` group

**Files:**
- Modify: `pyproject.toml` (add `lightgbm>=4.7`, `scikit-learn>=1.9`), `tests/conftest.py`
- Create: `src/f1predictor/features/__init__.py`, `features/helpers.py`, `features/current.py`, `tests/test_features_current.py`, `tests/test_features_leakage.py`

**Interfaces:**
- Consumes: `history_before`, `pre_race_view`.
- Produces:
  - `features/helpers.py`: `with_derived(history) -> pd.DataFrame` (adds `gain`, `dnf`, `teammate_finish` = mean finish of the other cars of the same constructor in that race).
  - Each group module exposes `COLUMNS: list[str]` and `compute(history, race) -> pd.DataFrame` (index = `race.index`, float64).
  - `features/__init__.py`: `FEATURE_GROUPS: dict[str, module]`, `feature_columns(groups) -> list[str]`, `build_features(history, race, groups) -> pd.DataFrame`, `build_feature_table(table, groups) -> pd.DataFrame` (one row per table row, built race by race from `history_before`).
- `conftest.build_table` change: a race entry may carry an optional fourth element, a dict of column overrides applied to every row of the race (for example `{"circuit_id": "monza"}`); a row may be a dict of overrides instead of a tuple (for example `{"driver_id": "d_a", "constructor_id": "red", "status": "Engine"}`).

- [ ] **Step 1: Install** `python -m pip install lightgbm scikit-learn`.
- [ ] **Step 2: Write the failing tests:**
```python
def test_grid_vs_teammate():   # red cars start 3rd and 5th, d_c alone in blue
    assert feats["grid_vs_teammate"].tolist() == [-2.0, 2.0, nan]   # compare with isna for the NaN
def test_field_size_and_qualifying_pass_through():  # field_size == rows in the race; missing qualifying stays NaN
def test_build_feature_table_equals_per_race_build_features(): ...
```
`test_features_leakage.py`, parametrized over `FEATURE_GROUPS`: scramble `finish_position`, `points`, `status` of every row at or after a target race (as in `tests/test_leakage.py`) and assert `build_features` for that race is identical.
- [ ] **Step 3: Run** `python -m pytest tests/test_features_current.py tests/test_features_leakage.py -v`. Expected: FAIL.
- [ ] **Step 4: Implement** the helpers, the `current` group and the registry.
- [ ] **Step 5: Run** the same command. Expected: PASS. Commit `Add feature infrastructure and current-race features`.

### Task 11: `form` group

**Files:** Create `src/f1predictor/features/form.py`, `tests/test_features_form.py`; register in `features/__init__.py`.

- [ ] **Step 1: Write the failing tests.** Table: three earlier races (2024, rounds 1-3), red cars `d_a`, `d_b`, blue car `d_c`:

  | Round | d_a (grid→finish) | d_b | d_c |
  |---|---|---|---|
  | 1 | 2→1 | 3→3 | 1→2 |
  | 2 | 2→3 | 1→5 | 3→1 |
  | 3 | 1→5 (`Engine`) | 2→2 | 3→3 |

  For `d_a` at round 4:
```python
assert f.loc[a, "driver_avg_finish_5"] == pytest.approx(3.0)
assert f.loc[a, "driver_avg_gain_5"] == pytest.approx(-4 / 3)
assert f.loc[a, "driver_dnf_rate_10"] == pytest.approx(1 / 3)
assert f.loc[a, "team_avg_finish_5"] == pytest.approx(9.5 / 3)   # red weekends: 2.0, 4.0, 3.5
assert f.loc[a, "team_avg_gain_5"] == pytest.approx(-4 / 3)
assert f.loc[a, "team_dnf_rate_10"] == pytest.approx(1 / 6)
```
  Plus: `test_window_drops_the_oldest_start` (finishes `[20, 1, 1, 1, 1, 1]` give `driver_avg_finish_5 == 1.0`); `test_rookie_has_nan_form` (Review Focus 1); `test_team_form_uses_the_current_constructor` (Review Focus 4: a driver who raced for blue in rounds 1-2 and red in round 3 gets red's weekends only, expected `team_avg_finish_5 == 11 / 6` for red cars finishing 2, 2 and `{1, 2}`); `test_points_and_rank_match_the_championship_baseline` (`points_before_race == -championship_order(...)`, the leader has rank 1).
- [ ] **Step 2: Run** `python -m pytest tests/test_features_form.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `COLUMNS` and `compute`.
- [ ] **Step 4: Run** the new tests and `tests/test_features_leakage.py`. Expected: PASS. Commit `Add form features`.

### Task 12: `track` group

**Files:** Create `src/f1predictor/features/track.py`, `tests/test_features_track.py`; register.

- [ ] **Step 1: Write the failing tests.** `d_a` raced at `monza` in 2023 (grid 4, finish 2) and 2024 (grid 3, finish 4) and at another circuit once (finish 1); race 2025 is at `monza`:
```python
assert f.loc[a, "driver_circuit_avg_finish"] == 3.0
assert f.loc[a, "driver_circuit_avg_gain"] == 0.5
assert f.loc[a, "driver_circuit_starts"] == 2
```
  Plus: `test_first_visit_is_nan_with_zero_starts` (Review Focus 1: a driver who never raced at `monza` has `NaN` averages and `driver_circuit_starts == 0`); `test_team_circuit_average_covers_all_cars_of_the_current_constructor`.
- [ ] **Step 2: Run** `python -m pytest tests/test_features_track.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the new tests and the leakage tests. Expected: PASS. Commit `Add track-history features`.

### Task 13: `career` group (experience and potential)

**Files:** Create `src/f1predictor/features/career.py`, `tests/test_features_career.py`; register.

- [ ] **Step 1: Write the failing tests:**
```python
def test_age_is_measured_at_the_race_date():          # born 1997-09-30, race 2024-03-02
    assert f.loc[a, "driver_age"] == pytest.approx(26.42, abs=0.02)
def test_missing_birth_date_gives_nan_age(): ...      # Review Focus 3
def test_starts_and_rookie_flag():                    # two earlier starts -> 2 and False; new driver -> 0 and True
def test_form_trend_is_negative_when_improving():     # finishes [10]*7 + [4]*3 -> -6.0
def test_form_trend_needs_at_least_six_starts(): ...  # five starts -> NaN
def test_beating_the_teammate_is_positive():          # own finishes 1, 2; teammate 3, 5 -> 2.5
def test_no_teammate_gives_nan(): ...                 # Review Focus 2
def test_races_with_team_resets_after_a_move(): ...   # Review Focus 4
```
- [ ] **Step 2: Run** `python -m pytest tests/test_features_career.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `driver_starts` counts starts since 2014 (the table's start), not the whole career.
- [ ] **Step 4: Run** the new tests and the leakage tests. Expected: PASS. Commit `Add career and potential features`.

### Task 14: Ranking predictor

**Files:** Create `src/f1predictor/models/__init__.py`, `src/f1predictor/models/ranker.py`, `tests/test_ranker.py`

**Interfaces:**
- Consumes: `build_features`, `build_feature_table`, `grid_order`, the predictor contract.
- Produces: `RankerPredictor(groups: Sequence[str], columns: Sequence[str] | None = None, params: dict | None = None)`, callable as a predictor. `columns` defaults to every column of the groups. Attribute `fit_count: int`.

Behaviour: at the first race of a season (or the first call) it fits `LGBMRanker(objective="lambdarank")` on every race in `history`, one group per race, label = `field_size - finish_position + 1`, features from `build_feature_table(history, groups)`; it returns `-model.predict(features)` so a lower score means earlier. With fewer than two earlier races it falls back to `grid_order`. Features of a past race never change, so they may be cached across refits. Fixed defaults (builder's call): 200 trees, learning rate 0.05, 15 leaves, `random_state=0`, `n_jobs=1`, `deterministic=True`.

- [ ] **Step 1: Write the failing tests:**
```python
def test_grid_only_ranker_orders_like_the_grid():      # table where finish == grid
    assert to_positions(predictor(history, race), race).tolist() == grid_positions
def test_refits_once_per_season():                     # two seasons, three rounds each
    assert predictor.fit_count == 2
def test_empty_history_falls_back_to_the_grid(): ...
def test_prediction_ignores_results_of_the_race_and_the_future():   # Review Focus 5
    # scramble from the target race, as in tests/test_leakage.py: identical predictions
```
- [ ] **Step 2: Run** `python -m pytest tests/test_ranker.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Real sanity check:** evaluate `RankerPredictor(("current",), ["grid_position"])` on 2018-2026. Expected: Spearman and MAE within 0.005 of `grid_order`'s (0.623 and 3.516). A larger gap means a bug. Commit `Add LightGBM ranking predictor`.

### Task 15: Ablation and results

**Files:**
- Modify: `src/f1predictor/eval/run_baselines.py` (give `format_markdown` a `title` and `intro` parameter)
- Create: `src/f1predictor/eval/run_models.py`, `docs/model-results.md` (generated)

- [ ] **Step 1:** `run_models.py` evaluates `grid_order` plus rankers over growing feature sets: `grid_only`, `+current`, `+form`, `+track`, `+career`, on 2018-2026, and writes the comparison with per-season tables to `docs/model-results.md`, plus a short "feature importance" list for the last model (LightGBM gain importance).
- [ ] **Step 2: Run** `python -m f1predictor.eval.run_models`. Expected: `grid_only` matches `grid_order`; every other row is reported as measured.
- [ ] **Step 3: Read the result honestly.** State in the results file which feature sets beat `grid_order` on Spearman and MAE and by how much, and which seasons they lose in. If none beat it, say so; do not tune on test seasons to force a win.
- [ ] **Step 4: Commit** `Add model ablation and results`, then push.

### Task 16: Per-driver models (experiment)

**Files:** Create `src/f1predictor/models/per_driver.py`, `tests/test_per_driver.py`; modify `run_models.py`.

**Interfaces:**
- Produces: `PerDriverPredictor(shared: RankerPredictor, min_races: int = 30)`, a predictor. Each driver with at least `min_races` earlier starts gets his own scikit-learn `Ridge` model predicting `finish_position` from the shared feature columns (training medians fill `NaN`), fitted on his own earlier races only and refitted at season boundaries. Every other driver gets the shared model's predicted position. Scores are predicted finishing positions, converted to ranks by the runner.

- [ ] **Step 1: Write the failing tests:** `test_driver_with_few_races_gets_the_shared_prediction`; `test_driver_with_enough_races_gets_his_own_model` (a driver whose finish equals his grid in 40 earlier races is predicted within 0.5 of his grid); `test_per_driver_prediction_ignores_the_race_and_the_future` (scramble check).
- [ ] **Step 2: Run** `python -m pytest tests/test_per_driver.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** The mix of per-driver predictions and shared positions on one scale is a known limitation of this experiment; note it in the results.
- [ ] **Step 4: Run** the new tests. Expected: PASS.
- [ ] **Step 5:** Add `per_driver` to `run_models.py`, rerun it and update `docs/model-results.md` with an explicit verdict: does a separate model per driver help, and for which drivers. Commit `Add per-driver model experiment`, then push.

---

## Done when

`docs/model-results.md` shows the baselines, the five feature sets and the per-driver experiment on the same 195 races, with a plain verdict on what helped, all tests pass, and every task is committed.
