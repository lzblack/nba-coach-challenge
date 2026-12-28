"""Tests for nbachallenge.value (check 19: what thresholds and skill are worth)."""

import numpy as np
import polars as pl
import pytest
from scipy.stats import norm

from nbachallenge import value as v


def test_p_challenge_without_dispersion_is_the_probit():
    s = np.array([1.0, -1.0])
    D = np.array([1.5, 1.5])
    lb = np.array([1.2, 1.2])
    assert np.allclose(v.p_challenge(s, D, lb), norm.cdf(s * D / 2 - lb / D))


def test_p_challenge_integrates_the_coach_threshold():
    s, D, lb, sd = np.array([1.0, -1.0]), np.array([1.4, 2.0]), np.array([0.9, 1.5]), 0.3
    x, w = np.polynomial.hermite_e.hermegauss(81)
    w = w / w.sum()
    direct = np.array([(w * norm.cdf(si * Di / 2 - (li + sd * x) / Di)).sum() for si, Di, li in zip(s, D, lb)])
    assert np.allclose(v.p_challenge(s, D, lb, sd), direct, atol=1e-10)


def test_implied_cost_and_optimal_threshold_are_inverse():
    G, lb, odds = np.array([1.6, 2.3]), np.array([1.1, 0.4]), np.array([12.0, 5.0])
    L = v.implied_cost(G, lb, odds)
    assert np.allclose(L, G * np.exp(lb) / odds)
    assert np.allclose(v.optimal_logb(G, L, odds), lb)


def _cell(n_inc=10, n_cor=90, D=1.5, G=1.6):
    s = np.r_[np.ones(n_inc), -np.ones(n_cor)]
    return s, np.full(s.size, D), np.full(s.size, G), np.full(s.size, n_cor / n_inc)


def test_net_value_peaks_at_the_optimal_threshold():
    s, D, G, odds = _cell()
    L = 0.4
    lb = v.optimal_logb(G, L, odds)
    best = v.net_value(s, D, lb, G, L)
    for d in (-0.2, 0.2):
        assert v.net_value(s, D, lb + d, G, L) < best


def test_threshold_dispersion_is_second_order_at_the_optimum_and_first_order_away():
    s, D, G, odds = _cell()
    L = 0.4
    lb = v.optimal_logb(G, L, odds)
    at = [v.coach_value_sd(s, D, lb, G, L, sd, "threshold") for sd in (0.1, 0.05)]
    assert at[0] / at[1] == pytest.approx(4.0, rel=0.05)
    off = [v.coach_value_sd(s, D, lb + 0.8, G, L, sd, "threshold") for sd in (0.1, 0.05)]
    assert off[0] / off[1] == pytest.approx(2.0, rel=0.05)


def test_skill_dispersion_is_first_order():
    s, D, G, odds = _cell()
    L = 0.4
    lb = v.optimal_logb(G, L, odds)
    sk = [v.coach_value_sd(s, D, lb, G, L, sd, "skill") for sd in (0.1, 0.05)]
    assert sk[0] / sk[1] == pytest.approx(2.0, rel=0.05)
    assert v.coach_value_sd(s, D, lb, G, L, 0.0, "skill") == 0.0


def test_break_even_skill_sd_matches_the_target():
    s, D, G, odds = _cell()
    L = 0.4
    lb = v.optimal_logb(G, L, odds)
    target = v.coach_value_sd(s, D, lb, G, L, 0.2, "threshold")
    sd = v.break_even_sd(s, D, lb, G, L, target)
    assert v.coach_value_sd(s, D, lb, G, L, sd, "skill") == pytest.approx(target, rel=1e-6)


def test_cell_inputs_base_rates_and_values():
    t = pl.DataFrame({"season": ["a", "a", "a", "a", "b", "b"], "kind": ["foul", "foul", "foul", "oob", "oob", "oob"],
                      "signal": [True, False, False, True, False, True]})
    pi1, G = v.base_rates(t), v.call_values(t, ftp=0.8, ppp=1.1)
    assert np.allclose(pi1, [1 / 3, 1 / 3, 1 / 3, 1.0, 0.5, 0.5])
    assert np.allclose(G, [1.6, 1.6, 1.6, 2.2, 2.2, 2.2])
    assert np.allclose(v.call_values(t, ftp=0.8, ppp=1.1, possession=True), [2.7, 2.7, 2.7, 2.2, 2.2, 2.2])


def test_coach_value_sd_rejects_an_unknown_kind():
    s, D, G, odds = _cell()
    with pytest.raises(ValueError):
        v.coach_value_sd(s, D, np.zeros(s.size), G, 0.4, 0.1, "luck")


# check 22: the cost of a failed challenge valued outside the challenge decisions

def test_option_value_sums_the_later_expected_values_in_the_same_team_game():
    t = pl.DataFrame({"game_id": ["g", "g", "g", "g", "h"], "team": ["A", "A", "A", "B", "A"], "period": [4, 4, 5, 4, 4],
                      "clock_sec": [100.0, 50.0, 200.0, 80.0, 30.0], "e": [0.1, 0.2, 0.4, 0.8, 1.6]})
    # A in g: 4th 1:40 sees the 0:50 and overtime rows; 0:50 sees overtime; overtime sees nothing
    assert v.option_value(t).to_list() == pytest.approx([0.6, 0.4, 0.0, 0.0, 0.0])


def test_timeout_win_recovers_a_known_effect():
    rng = np.random.default_rng(1)
    n = 4000
    diff = rng.integers(-2, 3, n)
    m = rng.integers(-3, 4, n)
    p = np.clip(0.5 + 0.1 * m + 0.04 * diff, 0, 1)
    df = pl.DataFrame({"game_id": [str(i) for i in range(n)], "to_diff": diff, "m200": m, "home_win": (rng.random(n) < p).astype(float)})
    b, se, n_used = v.timeout_win(df)
    assert n_used == n
    assert abs(b - 0.04) < 3 * se
    assert se < 0.02


def test_timeout_points_recovers_a_known_value_and_uses_close_games_only() -> None:
    rng = np.random.default_rng(3)
    n = 60000
    diff, m = rng.integers(-2, 3, n), rng.integers(-15, 16, n)
    p = 1 / (1 + np.exp(-(0.1 + 0.4 * m + 0.4 * 0.5 * diff)))  # a timeout is worth half a point
    df = pl.DataFrame({"game_id": [str(i) for i in range(n)], "to_diff": diff, "margin": m, "home_win": (rng.random(n) < p).astype(float)})
    b, se, used = v.timeout_points(df)
    assert used == int((np.abs(m) <= 10).sum())
    assert abs(b - 0.5) < 3 * se and 0.01 < se < 0.1
