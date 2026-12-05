"""Split the qualifying pace into a car part and a driver part with a hierarchical Bayesian model.

The data is the gap to the pole sitter in percent of the pole lap time, one value
per driver per race. The model, in percent of a lap (higher = slower):

    gap = car[team, race] + skill[driver, season] + noise

- The car level of a team in a season starts around a common level and then
  follows a random walk from season to season, with much more freedom in the
  seasons of a regulation change.
- In a single race the car level varies a little around its season level.
- A driver's skill starts around zero and follows a small random walk over his
  seasons, so careers can rise and fall.
- The noise is heavy-tailed (Student-t), so crashes, red flags and Q1 exits do
  not distort the fit.

Two drivers in the same car share the car term in a race, so their gap
difference tells the driver skills apart. Drivers who change team link the cars
together.

Known limitations: a driver knocked out in Q1 has his best time from Q1, set in
slower track conditions than Q3; the 2026 car level starts afresh but a team that
only renamed itself is kept as one lineage (see LINEAGE), which is a judgement call.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from jax import random
from numpyro.diagnostics import summary as mcmc_summary
from numpyro.infer import MCMC, NUTS

from f1predictor.features.pace import quali_gap_pct

# Seasons whose technical regulations changed, where a car can jump in pace.
REGULATION_CHANGES = (2022, 2026)

# Teams that were renamed or taken over keep one car lineage.
LINEAGE = {
    "lotus_f1": "alpine",
    "renault": "alpine",
    "alpine": "alpine",
    "marussia": "manor",
    "manor": "manor",
    "force_india": "aston_martin",
    "racing_point": "aston_martin",
    "aston_martin": "aston_martin",
    "toro_rosso": "rb",
    "alphatauri": "rb",
    "rb": "rb",
    "sauber": "sauber",
    "alfa": "sauber",
    "audi": "sauber",
}

STUDENT_T_DF = 4.0


@dataclass(frozen=True)
class SkillData:
    """Qualifying gaps as arrays of indices, ready for the model."""

    gap: np.ndarray  # (N,) gap to pole in percent
    driver: np.ndarray  # (N,) index into `drivers`
    season: np.ndarray  # (N,) index into `seasons`
    weekend: np.ndarray  # (N,) index of the (team, race) the car belongs to
    weekend_team: np.ndarray  # (W,) index into `teams`
    weekend_season: np.ndarray  # (W,) index into `seasons`
    team_start: np.ndarray  # (T,) first season index of each team
    driver_start: np.ndarray  # (D,) first season index of each driver
    reset: np.ndarray  # (S,) True in the seasons of a regulation change
    drivers: list[str]
    teams: list[str]
    seasons: list[int]


def prepare(table: pd.DataFrame, regulation_changes=REGULATION_CHANGES) -> SkillData:
    """Build the model data from a race table; rows without a qualifying time are left out."""
    frame = table.dropna(subset=["qualifying_time"]).copy()
    frame["gap"] = quali_gap_pct(frame)
    constructor = frame["constructor_id"].astype(str)
    frame["team"] = constructor.map(LINEAGE).fillna(constructor)
    frame["driver_id"] = frame["driver_id"].astype(str)

    drivers = sorted(frame["driver_id"].unique())
    teams = sorted(frame["team"].unique())
    seasons = sorted(int(s) for s in frame["season"].unique())
    driver_index = {name: i for i, name in enumerate(drivers)}
    team_index = {name: i for i, name in enumerate(teams)}
    season_index = {value: i for i, value in enumerate(seasons)}

    frame["d"] = frame["driver_id"].map(driver_index)
    frame["t"] = frame["team"].map(team_index)
    frame["s"] = frame["season"].map(season_index)
    frame["w"] = frame.groupby(["team", "season", "round"], sort=True).ngroup()

    weekends = frame.groupby("w")[["t", "s"]].first().sort_index()
    return SkillData(
        gap=frame["gap"].to_numpy(dtype="float64"),
        driver=frame["d"].to_numpy(),
        season=frame["s"].to_numpy(),
        weekend=frame["w"].to_numpy(),
        weekend_team=weekends["t"].to_numpy(),
        weekend_season=weekends["s"].to_numpy(),
        team_start=frame.groupby("t")["s"].min().reindex(range(len(teams))).to_numpy(),
        driver_start=frame.groupby("d")["s"].min().reindex(range(len(drivers))).to_numpy(),
        reset=np.array([season in regulation_changes for season in seasons]),
        drivers=drivers,
        teams=teams,
        seasons=seasons,
    )


def model(data: SkillData) -> None:
    """The NumPyro model, see the module docstring."""
    n_drivers, n_teams, n_seasons = len(data.drivers), len(data.teams), len(data.seasons)
    season_grid = jnp.arange(n_seasons)

    mu_car = numpyro.sample("mu_car", dist.Normal(1.0, 1.0))
    sigma_car = numpyro.sample("sigma_car", dist.HalfNormal(1.5))
    tau_season = numpyro.sample("tau_season", dist.HalfNormal(0.3))
    tau_reset = numpyro.sample("tau_reset", dist.HalfNormal(1.0))
    sigma_week = numpyro.sample("sigma_week", dist.HalfNormal(0.3))
    sigma_skill = numpyro.sample("sigma_skill", dist.HalfNormal(0.3))
    sigma_drift = numpyro.sample("sigma_drift", dist.HalfNormal(0.1))
    sigma_obs = numpyro.sample("sigma_obs", dist.HalfNormal(0.3))

    # car level of every team in every season: a random walk from the team's first season
    car_start = numpyro.sample("car_start", dist.Normal(0, 1).expand([n_teams]))
    car_step = numpyro.sample("car_step", dist.Normal(0, 1).expand([n_teams, n_seasons]))
    step_scale = jnp.where(jnp.asarray(data.reset), tau_reset, tau_season)
    after_start = season_grid[None, :] > jnp.asarray(data.team_start)[:, None]
    car = mu_car + sigma_car * car_start[:, None] + jnp.cumsum(car_step * step_scale * after_start, axis=1)
    numpyro.deterministic("car", car)

    # the car of a team in one race
    weekend_noise = numpyro.sample("weekend_noise", dist.Normal(0, 1).expand([len(data.weekend_team)]))
    weekend_car = car[data.weekend_team, data.weekend_season] + sigma_week * weekend_noise

    # skill of every driver in every season: a small random walk from his first season
    skill_start = numpyro.sample("skill_start", dist.Normal(0, 1).expand([n_drivers]))
    skill_step = numpyro.sample("skill_step", dist.Normal(0, 1).expand([n_drivers, n_seasons]))
    skill_after_start = season_grid[None, :] > jnp.asarray(data.driver_start)[:, None]
    skill = sigma_skill * skill_start[:, None] + jnp.cumsum(sigma_drift * skill_step * skill_after_start, axis=1)
    numpyro.deterministic("skill", skill)

    mean = weekend_car[data.weekend] + skill[data.driver, data.season]
    numpyro.sample("gap", dist.StudentT(STUDENT_T_DF, mean, sigma_obs), obs=data.gap)


HYPERPARAMETERS = [
    "mu_car", "sigma_car", "tau_season", "tau_reset", "sigma_week", "sigma_skill", "sigma_drift", "sigma_obs",
]


@dataclass(frozen=True)
class Fit:
    """Posterior samples and the checks that say whether to trust them."""

    samples: dict[str, np.ndarray]
    divergences: int
    max_r_hat: float
    min_n_eff: float


def fit(
    data: SkillData,
    num_warmup: int = 500,
    num_samples: int = 500,
    num_chains: int = 2,
    seed: int = 0,
) -> Fit:
    """Sample the posterior with NUTS."""
    numpyro.set_host_device_count(num_chains)
    sampler = NUTS(model, target_accept_prob=0.9)
    mcmc = MCMC(
        sampler, num_warmup=num_warmup, num_samples=num_samples, num_chains=num_chains, progress_bar=False
    )
    mcmc.run(random.PRNGKey(seed), data)

    by_chain = mcmc.get_samples(group_by_chain=True)
    checks = mcmc_summary({name: by_chain[name] for name in HYPERPARAMETERS}, group_by_chain=True)
    divergences = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    samples = {name: np.asarray(values) for name, values in mcmc.get_samples().items()}
    return Fit(
        samples=samples,
        divergences=divergences,
        max_r_hat=float(max(np.max(stats["r_hat"]) for stats in checks.values())),
        min_n_eff=float(min(np.min(stats["n_eff"]) for stats in checks.values())),
    )


def _interval(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return values.mean(axis=0), np.percentile(values, 5, axis=0), np.percentile(values, 95, axis=0)


def _present(data: SkillData, kind: str) -> np.ndarray:
    """Boolean grid (teams or drivers by seasons) of who actually has qualifying data."""
    if kind == "team":
        grid = np.zeros((len(data.teams), len(data.seasons)), dtype=bool)
        grid[data.weekend_team, data.weekend_season] = True
    else:
        grid = np.zeros((len(data.drivers), len(data.seasons)), dtype=bool)
        grid[data.driver, data.season] = True
    return grid


def car_pace(samples: dict[str, np.ndarray], data: SkillData) -> pd.DataFrame:
    """Gap of each team's car to the season's quickest car, in percent of a lap, with a 90% interval."""
    car = samples["car"]  # (n, T, S)
    present = _present(data, "team")
    rows = []
    for s, season in enumerate(data.seasons):
        teams = np.flatnonzero(present[:, s])
        level = car[:, teams, s]
        gap = level - level.min(axis=1, keepdims=True)
        mean, low, high = _interval(gap)
        for k, t in enumerate(teams):
            rows.append(
                {"season": season, "team": data.teams[t], "gap_pct": mean[k], "low": low[k], "high": high[k]}
            )
    return pd.DataFrame(rows).sort_values(["season", "gap_pct"], kind="stable").reset_index(drop=True)


def driver_advantage(samples: dict[str, np.ndarray], data: SkillData) -> pd.DataFrame:
    """Each driver's pace advantage over the average driver of that season, in percent of a lap.

    Positive means quicker than the average driver in the same season, in the same car.
    """
    skill = samples["skill"]  # (n, D, S)
    present = _present(data, "driver")
    rows = []
    for s, season in enumerate(data.seasons):
        drivers = np.flatnonzero(present[:, s])
        level = skill[:, drivers, s]
        advantage = level.mean(axis=1, keepdims=True) - level
        mean, low, high = _interval(advantage)
        for k, d in enumerate(drivers):
            rows.append(
                {
                    "season": season,
                    "driver": data.drivers[d],
                    "advantage_pct": mean[k],
                    "low": low[k],
                    "high": high[k],
                }
            )
    return pd.DataFrame(rows).sort_values(["season", "advantage_pct"], ascending=[True, False]).reset_index(drop=True)
