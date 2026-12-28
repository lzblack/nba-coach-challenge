"""Tests for nbachallenge.validation: roster strength from player ratings and coaching quality net of it (check 7)."""

import numpy as np
import polars as pl
import pytest

from nbachallenge import validation as v


def test_roster_index_weights_ratings_by_minutes_with_newcomers_at_the_newcomer_mean() -> None:
    mins = pl.DataFrame({"PLAYER_ID": [1, 2, 3], "TEAM_ID": 10, "GAME_ID": "g1", "season": "2021-22", "min": [240.0 * 0.5, 240.0 * 0.3, 240.0 * 0.2]})
    rapm = pl.DataFrame({"PLAYER_ID": [1, 2, 3, 4], "season": ["2020-21", "2020-21", "2021-22", "2021-22"], "net": [2.0, -1.0, -3.0, -1.0]})
    # prior season: players 1 and 2 rated; player 3 is new: the mean 2021-22 rating of players without a 2020-21 row (3 and 4: -2)
    r = v.roster_index(mins, rapm, prior=True)
    assert r.row(0) == ("g1", 10, pytest.approx(5 * (0.5 * 2.0 + 0.3 * -1.0 + 0.2 * -2.0)))
    r = v.roster_index(mins, rapm, prior=False)
    assert r["roster"][0] == pytest.approx(5 * 0.2 * -3.0)  # same season: players 1 and 2 have no 2021-22 row and count as average (0)


def test_coaching_quality_is_the_mean_residual_net_of_roster_and_home() -> None:
    rng = np.random.default_rng(1)
    n = 400
    games = [f"g{i}" for i in range(n)]
    own = rng.normal(0, 3, n)
    opp = rng.normal(0, 3, n)
    coach = rng.integers(0, 4, n)
    bonus = np.array([-2.0, 0.0, 1.0, 3.0])
    home = rng.integers(0, 2, n)
    margin = 1.5 * (own - opp) + 2.0 * home + bonus[coach] - bonus.mean()
    tgm = pl.DataFrame({"GAME_ID": games * 2, "TEAM_ID": [1] * n + [2] * n, "margin": np.concatenate([margin, -margin]),
                        "home": np.concatenate([home, 1 - home]).astype(bool), "coach_id": np.concatenate([coach, np.full(n, 9)]),
                        "season": "2021-22"})
    roster = pl.DataFrame({"GAME_ID": games * 2, "TEAM_ID": [1] * n + [2] * n, "roster": np.concatenate([own, opp])})
    q, fit = v.quality(tgm, roster)
    got = dict(q.select("coach_id", "quality").iter_rows())
    assert fit["slope"] == pytest.approx(1.5, abs=0.05)
    assert got[3] - got[0] == pytest.approx(5.0, abs=0.2) and got[2] - got[1] == pytest.approx(1.0, abs=0.2)


def test_correlations_across_coaches() -> None:
    a = pl.DataFrame({"coach_id": [1, 2, 3, 4, 5], "quality": [1.0, 2.0, 3.0, 4.0, 5.0]})
    b = pl.DataFrame({"coach_id": [1, 2, 3, 4, 5], "c_eb": [2.0, 4.0, 6.0, 8.0, 10.0], "d_eb": [5.0, 4.0, 3.0, 2.0, 1.0]})
    r = v.correlations(a, b, ["c_eb", "d_eb"], 50, np.random.default_rng(2))
    assert r["c_eb"]["corr"] == pytest.approx(1.0) and r["d_eb"]["corr"] == pytest.approx(-1.0) and r["c_eb"]["coaches"] == 5


def test_correlations_skip_coaches_missing_a_column() -> None:
    a = pl.DataFrame({"coach_id": [1, 2, 3, 4, 5, 6], "quality": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    b = pl.DataFrame({"coach_id": [1, 2, 3, 4, 5, 6], "c_eb": [2.0, 4.0, 6.0, 8.0, 10.0, None], "frequency": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    r = v.correlations(a, b, ["c_eb", "frequency"], 50, np.random.default_rng(2))
    assert r["c_eb"]["corr"] == pytest.approx(1.0) and r["c_eb"]["coaches"] == 5 and r["frequency"]["coaches"] == 6
