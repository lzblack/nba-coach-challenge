"""The challenge budget (budget.py): limit cases against the static benchmark and hand-solved sequences."""
import numpy as np
import polars as pl
import pytest
from scipy.stats import norm

from nbachallenge import budget as bd
from nbachallenge import value as vl


def frame(rows):
    """rows: (game_id, team, season, period, clock_sec, signal, ch_left, n_prior)."""
    return pl.DataFrame(rows, schema=["game_id", "team", "season", "period", "clock_sec", "signal", "ch_left", "n_prior"], orient="row")


def games(rows, D=1.3, G=1.8, q=0.1):
    f = frame(rows)
    n = f.height
    return bd.pack(f, np.full(n, D), np.full(n, G), np.full(n, q)), f


def test_pack_orders_calls_in_time_and_sets_start_states():
    g, _ = games([("a", "X", "2020-21", 4, 30.0, True, True, 0), ("a", "X", "2020-21", 4, 90.0, False, True, 0),
                  ("b", "Y", "2024-25", 4, 50.0, True, True, 1), ("c", "Z", "2024-25", 4, 50.0, True, False, 1)])
    assert g.q.shape == (3, 2)
    assert list(g.valid.sum(axis=1)) == [2, 1, 1]
    assert list(g.sig[0]) == [False, True]          # 90 s before 30 s
    assert list(g.row[0]) == [1, 0]
    assert list(g.start) == [0, 1, -1] and list(g.post) == [False, True, True]


def test_one_call_matches_the_static_cutoff_at_L_equal_T():
    T, D, G, q = 0.3, 1.3, 1.8, 0.1
    g, _ = games([("a", "X", "2020-21", 4, 60.0, True, True, 0)], D, G, q)
    _, H, F = bd.backward(g, T)
    s = np.array([1.0, -1.0])
    p = vl.p_challenge(s, np.full(2, D), vl.optimal_logb(np.full(2, G), T, np.full(2, (1 - q) / q)))
    assert H[0, 0, 0] == pytest.approx(p[0]) and F[0, 0, 0] == pytest.approx(p[1])
    assert bd.optimal_miss_share(g, T) == pytest.approx(1 - p[0])


def test_second_challenge_cutoff_is_T_over_G():
    T, D, G, q = 0.3, 1.3, 1.8, 0.1
    g, _ = games([("a", "X", "2024-25", 4, 60.0, True, True, 1)], D, G, q)
    _, H, _ = bd.backward(g, T)
    ps = T / G
    x = (np.log(ps / (1 - ps)) - np.log(q / (1 - q))) / D
    assert H[0, 0, 1] == pytest.approx(norm.sf(x - D / 2))


def test_two_calls_before_2023_24_hand_solved():
    T, D, G, q = 0.2, 1.3, 1.8, 0.1
    g, _ = games([("a", "X", "2020-21", 4, 90.0, True, True, 0), ("a", "X", "2020-21", 4, 30.0, False, True, 0)], D, G, q)
    W, H, F = bd.backward(g, T)
    # last call: static cutoff T / (G + T); its value
    h1, f1 = bd._rates(np.array([T / (G + T)]), np.array([q]), np.array([D]))
    w1 = q * h1[0] * G - (1 - q) * f1[0] * T
    assert W[0, 1, 0] == pytest.approx(w1)
    # first call: cutoff (w1 + T) / (G + T), any use spends the challenge
    h0, _ = bd._rates(np.array([(w1 + T) / (G + T)]), np.array([q]), np.array([D]))
    assert H[0, 0, 0] == pytest.approx(h0[0])
    assert H[0, 0, 0] < h1[0]  # holding a later call raises the bar
    # forward: call 1 incorrect, call 2 correct; only call 1 counts in the miss share
    assert bd.optimal_miss_share(g, T) == pytest.approx(1 - h0[0])


def test_success_on_first_challenge_from_2023_24_leads_to_the_second():
    T = 0.2
    g, _ = games([("a", "X", "2024-25", 4, 90.0, True, True, 0), ("a", "X", "2024-25", 4, 30.0, True, True, 0)])
    _, H, F = bd.backward(g, T)
    P, chal = bd.forward(g, H, F)
    assert P[0, 1, 1] == pytest.approx(H[0, 0, 0])        # reached the second state by a success
    assert P[0, 1, 0] == pytest.approx(1 - H[0, 0, 0])
    assert chal[0, 1] == pytest.approx(P[0, 1, 0] * H[0, 1, 0] + P[0, 1, 1] * H[0, 1, 1])


def test_padding_does_not_change_results():
    rows = [("a", "X", "2020-21", 4, 90.0, True, True, 0), ("a", "X", "2020-21", 4, 30.0, False, True, 0)]
    g1, _ = games(rows[:1])
    g2, _ = games(rows[:1] + [("b", "Y", "2020-21", 4, 90.0, False, True, 0), ("b", "Y", "2020-21", 4, 80.0, False, True, 0)])
    _, H1, F1 = bd.backward(g1, 0.2)
    _, H2, F2 = bd.backward(g2, 0.2)
    assert H1[0, 0, 0] == pytest.approx(H2[0, 0, 0])
    assert bd.optimal_miss_share(g1, 0.2) == pytest.approx(bd.optimal_miss_share(g2, 0.2))


def test_no_challenge_held_is_left_out():
    g, _ = games([("a", "X", "2020-21", 4, 60.0, True, False, 1), ("b", "Y", "2020-21", 4, 60.0, True, True, 0)])
    _, H, F = bd.backward(g, 0.2)
    assert bd.optimal_miss_share(g, 0.2) == pytest.approx(1 - H[1, 0, 0])


def test_impulse_balance_reduces_to_the_static_one_with_single_calls():
    rng = np.random.default_rng(1)
    n, T, sd_b = 40, 0.3, 0.2
    rows = [(f"g{i}", "X", "2020-21", 4, 60.0, bool(rng.random() < 0.3), True, 0) for i in range(n)]
    f = frame(rows)
    D, G, q = rng.uniform(1, 1.6, n), rng.uniform(1.5, 2.3, n), rng.uniform(0.05, 0.2, n)
    B = rng.normal(0.5, 0.3, n)
    g = bd.pack(f, D, G, q)
    Bg = B[g.row[:, 0]][:, None]
    s = np.where(f["signal"].to_numpy(), 1.0, -1.0)
    # the static version charges L on failures and credits G on misses over the trials given (expected, not truth):
    # with one call per game and the truth known, the budget version's impulses weight by the truth instead
    down, up = bd.impulses(g, T, *bd.threshold_policy(g, Bg, sd_b))
    p = vl.p_challenge(s, D, B, sd_b)
    inc = s > 0
    assert down == pytest.approx(float((G[inc] * (1 - p[inc])).sum()))
    assert up == pytest.approx(2.0 * T * float(p[~inc].sum()))


def test_T_matching_inverts_the_optimal_miss_share():
    g, _ = games([("a", "X", "2020-21", 4, 90.0, True, True, 0), ("a", "X", "2020-21", 4, 30.0, True, True, 0),
                  ("b", "Y", "2024-25", 4, 50.0, True, True, 0)])
    T = bd.T_matching(g, 0.4)
    assert bd.optimal_miss_share(g, T) == pytest.approx(0.4, abs=1e-5)
    assert bd.optimal_miss_share(g, 0.0) < bd.optimal_miss_share(g, 0.2) < bd.optimal_miss_share(g, 1.0)


def test_call_stakes_without_later_calls_are_G_and_T():
    g, _ = games([("a", "X", "2020-21", 4, 60.0, True, True, 0), ("b", "Y", "2024-25", 4, 60.0, True, True, 1)], G=1.8)
    forgone, loss = bd.call_stakes(g, 0.3, np.full(g.q.shape, 0.5), 0.1, np.array([[0], [1]]))
    assert forgone[0, 0] == pytest.approx(1.8) and loss[0, 0] == pytest.approx(0.3)
    assert forgone[1, 0] == pytest.approx(1.8 - 0.3) and loss[1, 0] == pytest.approx(0.3)


def test_only_the_timeout_counts_twice_when_the_challenge_right_is_a_forgone_gain():
    """Two loss conventions: the whole failure (W_h + T) weighted lam, or the timeout T alone with W_h, the later use of
    the challenge, counted once. They differ by (lam - 1) x W_h per failure and agree with a single call (W_h = 0)."""
    rows = [("a", "X", "2020-21", 4, 90.0, False, True, 0), ("a", "X", "2020-21", 4, 30.0, True, True, 0), ("b", "Y", "2024-25", 4, 50.0, False, True, 0)]
    g, _ = games(rows)
    T, pol = 0.3, bd.threshold_policy(g, np.full(g.q.shape, 1.0), 0.2)
    d2, u2 = bd.impulses(g, T, *pol, lam=2.0)
    d1, u1 = bd.impulses(g, T, *pol, lam=1.0)
    dt, ut = bd.impulses(g, T, *pol, lam=2.0, option_loss=False)
    W, H, F = bd.backward(g, T, pol)
    P, C = bd.forward(g, H, F)
    fa = float(C[g.valid & ~g.sig].sum())
    assert dt == pytest.approx(d2) == pytest.approx(d1)
    assert ut == pytest.approx(u1 + T * fa) and u1 < ut < u2
    one, _ = games([("b", "Y", "2020-21", 4, 50.0, False, True, 0)])
    p1 = bd.threshold_policy(one, np.full(one.q.shape, 1.0), 0.2)
    assert bd.impulses(one, T, *p1, option_loss=False)[1] == pytest.approx(bd.impulses(one, T, *p1)[1])
    B = np.full(g.q.shape, 1.0)
    assert bd.impulse_balance(g, T, B, 0.2, option_loss=False)["miss_share"] < bd.impulse_balance(g, T, B, 0.2)["miss_share"]


def test_spent_rights_count_as_uncorrected_errors_on_the_common_population():
    """uncorrected_share: among incorrect calls of team-games that start the window with a challenge, the expected
    share not corrected, whether passed up or met with no challenge left; the conditional miss share leaves the second
    kind out, so it is never larger."""
    g, _ = games([("a", "X", "2020-21", 4, 90.0, True, True, 0), ("a", "X", "2020-21", 4, 30.0, True, True, 0), ("b", "Y", "2020-21", 4, 30.0, True, False, 1)])
    _, H, F = bd.backward(g, 0.1)
    P, C = bd.forward(g, H, F)
    want = 1 - C[g.valid & g.sig & (g.start[:, None] >= 0)].sum() / 2
    assert bd.uncorrected_share(g, C) == pytest.approx(want)
    assert bd.uncorrected_share(g, C) > bd.miss_share(g, P, C)
