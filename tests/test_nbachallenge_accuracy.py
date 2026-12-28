"""Tests for nbachallenge.accuracy: heterogeneity (DerSimonian-Laird, Q-profile), meta-regression, the Q-test power,
season-to-season correlation, two-way coach and team effects, and the split-sample slope."""

from datetime import date

import numpy as np
import pandas as pd
import polars as pl
import pytest
import statsmodels.formula.api as smf
from scipy.stats import chi2

from nbachallenge import accuracy as a


def test_dersimonian_laird_on_a_hand_computed_case() -> None:
    v = np.full(3, 0.01)
    r = a.hetero(np.array([0.0, 0.2, 0.4]), v)
    # Q = 100 * (0.04 + 0 + 0.04) = 8; tau2 = (8 - 2) / (300 - 30000 / 300) = 0.03
    assert r["q"] == pytest.approx(8.0) and r["tau"] == pytest.approx(np.sqrt(0.03)) and r["p"] == pytest.approx(chi2.sf(8, 2))
    flat = a.hetero(np.array([0.0, 0.1, 0.2]), v)  # Q = 2 = k - 1: no excess
    assert flat["tau"] == pytest.approx(0.0, abs=1e-6) and flat["lo"] == 0.0


def test_q_profile_interval_solves_the_generalized_q() -> None:
    rng = np.random.default_rng(1)
    v = rng.uniform(0.002, 0.01, 40)
    y = rng.normal(0, 0.08, 40) + rng.normal(0, np.sqrt(v))
    r = a.hetero(y, v)
    assert 0 < r["lo"] < r["tau"] < r["hi"]
    assert a.qgen(y, v, r["lo"] ** 2) == pytest.approx(chi2.ppf(0.975, 39), rel=1e-6)
    assert a.qgen(y, v, r["hi"] ** 2) == pytest.approx(chi2.ppf(0.025, 39), rel=1e-6)


def test_meta_regression_takes_out_what_the_moderator_explains() -> None:
    x = np.linspace(-1, 1, 30)
    v = np.full(30, 1e-6)
    r = a.meta_reg(0.1 + 0.05 * x, v, x)
    assert r["slope"] == pytest.approx(0.05) and r["tau"] == pytest.approx(0.0, abs=1e-6)


def test_q_test_power_rises_with_the_spread() -> None:
    d = pl.DataFrame({"g": np.repeat(np.arange(30), 100), "p": 0.5})
    rng = np.random.default_rng(2)
    out = a.power_q(d, "g", "p", [0.0, 0.2], 200, rng)
    assert out[0]["power"] < 0.12 and out[1]["power"] == 1.0


def test_group_stats_are_mean_residuals_and_binomial_variances() -> None:
    d = pl.DataFrame({"g": [1, 1, 2], "y": [1, 0, 1], "p": [0.5, 0.5, 0.8]})
    y, v, n = a.group_stats(d, "g", "y", "p")
    assert y.tolist() == pytest.approx([0.0, 0.2]) and v.tolist() == pytest.approx([0.5 / 4, 0.16]) and n.tolist() == [2, 1]


def test_season_correlation_of_consecutive_seasons_only() -> None:
    d = pl.DataFrame({"coach_id": [1] * 4 + [2] * 4 + [3] * 2, "season": ["2019-20", "2019-20", "2020-21", "2020-21"] * 2 + ["2019-20", "2022-23"],
                      "y": [1, 1, 1, 1, 0, 0, 0, 0, 1, 0], "p": 0.5})
    r = a.season_corr(d, 50, np.random.default_rng(3))
    assert r["pairs"] == 2 and r["corr"] == pytest.approx(1.0)


def test_two_way_f_tests_match_statsmodels() -> None:
    rng = np.random.default_rng(4)
    n = 600
    df = pl.DataFrame({"coach": rng.integers(0, 6, n).astype(str), "team": rng.integers(0, 5, n).astype(str),
                       "season": rng.integers(0, 3, n).astype(str), "half": rng.integers(0, 2, n)})
    df = df.with_columns(pl.Series("y", rng.random(n) + (df["coach"] == "1").cast(pl.Float64).to_numpy() * 0.3))
    r = a.two_way(df, "y")
    pdf = pd.DataFrame(df.to_dict(as_series=False))
    full, no_c = smf.ols("y ~ C(coach) + C(team) + C(season)", pdf).fit(), smf.ols("y ~ C(team) + C(season)", pdf).fit()
    f = ((no_c.ssr - full.ssr) / (no_c.df_resid - full.df_resid)) / (full.ssr / full.df_resid)
    assert r["f_coach"] == pytest.approx(f) and r["r2_both"] == pytest.approx(full.rsquared)
    assert r["df_resid"] == full.df_resid


def test_split_slope_equals_the_coach_level_slope_when_coaches_are_homogeneous() -> None:
    g = np.repeat(np.arange(10), 20)
    ch = np.repeat(np.linspace(0, 0.5, 10), 20)
    miss = 2 * ch + 0.1
    z = np.zeros_like(ch)
    assert a.split_slope(g, ch, miss, z, z, np.random.default_rng(5)) == pytest.approx(2.0)


def test_challenge_and_frequency_samples() -> None:
    ch = pl.DataFrame({"game_id": ["g1", "g1", "g2"], "challenger": ["AAA", "BBB", "AAA"], "season": "2021-22", "won": [True, False, True],
                       "ctype": ["foul", "gt_bi", "unknown"], "period": [4, 2, 5], "sec": [100.0, 10.0, 10.0]})
    tg = pl.DataFrame({"game_id": ["g1", "g1", "g2", "g3"], "team": ["AAA", "BBB", "AAA", "AAA"], "coach_id": [1, None, 1, 1], "season": "2021-22",
                       "date": [date(2021, 10, 20), date(2021, 10, 20), date(2021, 10, 22), date(2021, 10, 24)]})
    c = a.challenge_sample(ch, tg, ["2021-22"])
    assert c.select("team", "ct", "late", "y").rows() == [("AAA", "foul", 1, 1), ("AAA", "other", 1, 1)]
    f = a.frequency_sample(ch, tg, ["2021-22"])
    assert f.sort("game_id")["y"].to_list() == [1, 1, 0] and f["p"].to_list() == pytest.approx([2 / 3] * 3)


def test_two_way_counts_only_the_rank_coaches_add_when_they_are_nested_in_teams() -> None:
    # coaches 0-5, each with one team (team = coach // 2): coach dummies add 6 - 3 = 3 dimensions beyond the teams
    rng = np.random.default_rng(6)
    n = 900
    coach = rng.integers(0, 6, n)
    df = pl.DataFrame({"coach": coach.astype(str), "team": (coach // 2).astype(str), "season": rng.integers(0, 2, n).astype(str),
                       "half": rng.integers(0, 2, n), "y": rng.random(n)})
    r = a.two_way(df, "y")
    assert r["df_coach"] == 3 and r["df_team"] == 0


def test_challenges_of_one_game_share_its_half() -> None:
    from nbachallenge import accuracy as acc
    pn = pl.DataFrame({"season": ["2020-21"] * 3, "game_id": ["g1", "g2", "g3"], "team": ["X"] * 3, "coach_id": [1] * 3,
                       "date": [1, 2, 3], "seq": [0, 0, 0], "n": [2, 1, 1]})
    ch = pl.DataFrame({"season": ["2020-21"] * 4, "game_id": ["g1", "g1", "g2", "g3"], "challenger": ["X"] * 4, "team": ["X"] * 4,
                       "won": [True, False, True, False], "ctype": ["foul"] * 4, "period": [2, 4, 3, 1], "sec": [100.0, 50.0, 30.0, 20.0]})
    tg = pn.select("game_id", "team", "coach_id", "date", "seq")
    _, cl = acc.coach_team_frames(pn, ch, tg, ["2020-21"])
    halves = dict(zip(cl["game_id"], cl["half"]))
    assert cl.filter(pl.col("game_id") == "g1")["half"].n_unique() == 1
    assert halves["g1"] != halves["g2"] and halves["g1"] == halves["g3"]


def test_season_corr_bootstraps_coaches_and_reports_raw_and_season_versions() -> None:
    import numpy as np
    from nbachallenge import accuracy as acc
    rng = np.random.default_rng(3)
    rows = []
    for c in range(12):
        for k, sn in enumerate(["2019-20", "2020-21", "2021-22"]):
            for i in range(10):
                y = int(rng.random() < 0.4 + 0.02 * c + 0.1 * k)
                rows.append((c, sn, y))
    d = pl.DataFrame(rows, schema=["coach_id", "season", "y"], orient="row").with_columns(pl.col("y").mean().over("season").alias("p"))
    r = acc.season_corr(d, 200, rng)
    assert r["pairs"] == 24 and r["coaches"] == 12 and r["lo"] <= r["corr"] <= r["hi"]
    assert abs(r["corr_season"] - r["corr"]) < 1e-12            # p is the season mean here
    assert r["corr_raw"] > r["corr_season"]                      # the common rise across seasons adds persistence
    assert r["n_median_all_coach_seasons"] == 10
