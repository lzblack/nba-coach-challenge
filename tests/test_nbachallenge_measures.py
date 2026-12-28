"""Tests for nbachallenge.measures (checks 23-25: what the success rate measures)."""

import numpy as np
import polars as pl
import pytest
from scipy.stats import norm

from nbachallenge import measures as ms


def _games(n_coach: int, n_game: int, trait: np.ndarray, rng: np.random.Generator, coef: float) -> pl.DataFrame:
    rows = []
    for c in range(n_coach):
        for g in range(n_game):
            rows.append({"coach_id": c, "game_id": f"{c}-{g}", "v": coef * trait[c] + rng.normal()})
    return pl.DataFrame(rows)


def test_halves_split_each_coachs_games():
    keys = pl.DataFrame({"coach_id": [1, 1, 1, 1, 2, 2], "game_id": ["a", "b", "c", "d", "e", "f"]})
    h = ms.halves(keys, np.random.default_rng(0))
    assert set(h.columns) == {"coach_id", "game_id", "half"}
    assert h.height == 6 and set(h["half"].to_list()) <= {0, 1}
    assert h.filter(pl.col("coach_id") == 1)["half"].sum() == 2  # two of four games in each half


def test_split_corr_finds_a_shared_trait_and_not_an_absent_one():
    rng = np.random.default_rng(3)
    trait = rng.normal(size=60)
    x = _games(60, 40, trait, rng, 1.0)
    y_related = _games(60, 40, trait, rng, 1.0)
    y_unrelated = _games(60, 40, rng.normal(size=60), rng, 1.0)
    r1 = ms.split_corr(x, "v", y_related, "v", splits=10, perms=200, rng=rng)
    r0 = ms.split_corr(x, "v", y_unrelated, "v", splits=10, perms=200, rng=rng)
    assert r1["r"] > 0.5 and r1["p"] < 0.01
    assert abs(r0["r"]) < 0.3 and r0["p"] > 0.01
    assert r1["coaches"] == 60


def test_split_corr_uses_games_from_opposite_halves():
    # x and y identical per game: same-half correlation would be 1; opposite halves see only the coach trait (none here)
    rng = np.random.default_rng(5)
    x = _games(50, 30, np.zeros(50), rng, 0.0)
    r = ms.split_corr(x, "v", x, "v", splits=10, perms=100, rng=rng)
    assert abs(r["r"]) < 0.3


def test_success_rate_and_its_sd_across_coaches():
    D, C, pi1 = 1.5, 0.8, 0.1
    H, F = norm.cdf(D / 2 - C), norm.cdf(-D / 2 - C)
    assert ms.success_rate(D, C, pi1) == pytest.approx(pi1 * H / (pi1 * H + (1 - pi1) * F))
    assert ms.success_sd(D, C, pi1, 0.0, "threshold") == 0.0
    rng = np.random.default_rng(0)
    u = rng.normal(0, 0.3, 400_000)
    mc_thr = np.std(ms.success_rate(D, C + u, pi1))
    mc_sk = np.std(ms.success_rate(D + u, C, pi1))
    assert ms.success_sd(D, C, pi1, 0.3, "threshold") == pytest.approx(mc_thr, rel=0.01)
    assert ms.success_sd(D, C, pi1, 0.3, "skill") == pytest.approx(mc_sk, rel=0.01)
    with pytest.raises(ValueError):
        ms.success_sd(D, C, pi1, 0.3, "luck")


def test_simulated_season_correlation_without_and_with_coach_differences():
    rng = np.random.default_rng(2)
    n_prev = np.full(150, 20)
    n_now = np.full(150, 20)
    none = ms.sim_season_corr(n_prev, n_now, 0.5, 0.0, 400, rng)
    big = ms.sim_season_corr(np.full(150, 2000), np.full(150, 2000), 0.5, 0.15, 200, rng)
    assert abs(np.mean(none)) < 0.02
    assert np.mean(big) > 0.9


def test_split_corr_rank_option_is_a_rank_correlation():
    rng = np.random.default_rng(7)
    trait = rng.normal(size=60)
    rows_x, rows_y = [], []
    for c in range(60):
        for g in range(400):
            rows_x.append({"coach_id": c, "game_id": f"{c}-{g}", "v": trait[c] + 0.1 * rng.normal()})
            rows_y.append({"coach_id": c, "game_id": f"{c}-{g}", "v": np.exp(3 * trait[c]) + 0.1 * rng.normal()})
    x, y = pl.DataFrame(rows_x), pl.DataFrame(rows_y)
    rank = ms.split_corr(x, "v", y, "v", splits=3, perms=20, rng=rng, rank=True)
    pearson = ms.split_corr(x, "v", y, "v", splits=3, perms=20, rng=rng)
    assert rank["r"] > 0.97 and rank["r"] > pearson["r"] + 0.1
