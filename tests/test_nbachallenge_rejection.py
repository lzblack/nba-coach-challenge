"""Tests for nbachallenge.rejection: the trial-level linear probability models (shifts on correct and on incorrect
calls), the main sample, the full-game panel models and the cost arithmetic."""

from datetime import date

import numpy as np
import pandas as pd
import polars as pl
import pytest
import statsmodels.formula.api as smf

from nbachallenge import rejection as rj


def trials(n: int = 3000, seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    coach = rng.integers(0, 20, n)
    signal = rng.random(n) < 0.08
    prev = rng.choice(["fail", "success", "none"], n, p=[0.3, 0.6, 0.1])
    p = 0.05 + 0.5 * signal - 0.02 * (prev == "fail")
    return pl.DataFrame({"coach_id": coach, "signal": signal, "challenged": rng.random(n) < p, "prev": prev,
                         "lead_won": rng.random(n) < 0.6, "season": rng.choice(["2021-22", "2022-23", "2023-24"], n),
                         "kind": rng.choice(["foul", "oob"], n), "period": rng.choice([4, 5], n, p=[0.9, 0.1]),
                         "margin": rng.integers(-3, 4, n), "clock_sec": rng.uniform(0, 120, n)}).with_columns(
        pl.when(pl.col("prev") == "none").then(None).otherwise(pl.col("prev") == "success").alias("prev_won"))


def test_main_sample_needs_a_previous_challenge_and_codes_the_shifts() -> None:
    el = rj.prepare(trials())
    assert el["prev_won"].null_count() == 0 and set(el["prev_fail"].unique().to_list()) == {0, 1}
    assert el.select((pl.col("ot") == (pl.col("period") >= 5).cast(pl.Int64)).all()).item()
    assert el.select((pl.col("mg") == pl.col("margin").clip(-10, 10)).all()).item()


def test_lpm_shifts_equal_the_interaction_model() -> None:
    el = rj.prepare(trials())
    r = rj.lpm(el, ["prev_fail"])
    pdf = pd.DataFrame(el.select("challenged", "signal", "prev_fail", "season", "kind", "ot", "coach_id")
                       .with_columns(pl.col("challenged", "signal").cast(pl.Int64)).to_dict(as_series=False))
    sm = smf.ols("challenged ~ signal * prev_fail + C(season) + C(kind) + ot + C(coach_id)", pdf).fit(
        cov_type="cluster", cov_kwds={"groups": pdf["coach_id"]})
    tt = sm.t_test("prev_fail + signal:prev_fail = 0")
    assert r["prev_fail"]["correct"][0] == pytest.approx(sm.params["prev_fail"]) and r["prev_fail"]["correct"][1] == pytest.approx(sm.bse["prev_fail"])
    assert r["prev_fail"]["incorrect"][0] == pytest.approx(float(np.squeeze(tt.effect)))
    assert r["prev_fail"]["incorrect"][1] == pytest.approx(float(np.squeeze(tt.sd)))
    assert r["wrong"][0] == pytest.approx(sm.params["signal"]) and r["n"] == len(pdf) and r["coaches"] == 20


def test_lpm_without_coach_effects_and_with_extra_controls() -> None:
    el = rj.prepare(trials())
    r = rj.lpm(el, ["prev_fail"], fe=["season", "kind"], num=["ot", "mg", "clock_sec"])
    pdf = pd.DataFrame(el.select("challenged", "signal", "prev_fail", "season", "kind", "ot", "mg", "clock_sec", "coach_id")
                       .with_columns(pl.col("challenged", "signal").cast(pl.Int64)).to_dict(as_series=False))
    sm = smf.ols("challenged ~ signal * prev_fail + C(season) + C(kind) + ot + mg + clock_sec", pdf).fit(
        cov_type="cluster", cov_kwds={"groups": pdf["coach_id"]})
    assert r["prev_fail"]["correct"][0] == pytest.approx(sm.params["prev_fail"])


def test_lags_report_failure_minus_success() -> None:
    rng = np.random.default_rng(3)
    n = 2000
    pn = pl.DataFrame({"any_ch": (rng.random(n) < 0.4).astype(int), "coach_id": rng.integers(0, 15, n), "season": rng.choice(["a", "b"], n),
                       "week": rng.integers(0, 5, n), **{f"fail_{k}": rng.integers(0, 2, n) for k in range(1, 6)},
                       **{f"succ_{k}": rng.integers(0, 2, n) for k in range(1, 6)}})
    out = rj.lags(pn)
    pdf = pd.DataFrame(pn.to_dict(as_series=False))
    rhs = " + ".join([f"fail_{k}" for k in range(1, 6)] + [f"succ_{k}" for k in range(1, 6)])
    sm = smf.ols(f"any_ch ~ {rhs} + C(coach_id) + C(season) + C(week)", pdf).fit(cov_type="cluster", cov_kwds={"groups": pdf["coach_id"]})
    tt = sm.t_test("fail_2 - succ_2 = 0")
    assert out[1]["diff"][0] == pytest.approx(float(np.squeeze(tt.effect))) and out[1]["diff"][1] == pytest.approx(float(np.squeeze(tt.sd)))


def test_full_game_panel_rows() -> None:
    pn = pl.DataFrame({"coach_id": [1, 1, 1], "season": "2021-22", "date": [date(2021, 10, 20), date(2021, 10, 30), date(2021, 11, 2)],
                       "n": [1, 0, 2], "prev_won": [None, False, False], "lead_won": [True, True, None], "week": [0, 1, 1]})
    f = rj.full_game(pn, ["2021-22"])
    assert f["any_ch"].to_list() == [1, 0, 1] and f["prev_fail"].to_list() == [None, 1, 1] and f["lead_fail"].to_list() == [0, 0, None]


def test_full_game_opponent_uses_the_immediately_previous_game_only() -> None:
    """The opponent regression compares outcomes of the game just before (gap 1), where
    the opponent also challenged; earlier games carried forward are left out."""
    rng = np.random.default_rng(4)
    n = 1500
    f = pl.DataFrame({"any_ch": (rng.random(n) < 0.4).astype(int), "coach_id": rng.integers(0, 15, n), "season": rng.choice(["a", "b"], n),
                      "week": rng.integers(0, 5, n), "prev_fail": rng.integers(0, 2, n), "gap": rng.integers(1, 4, n),
                      "opp": rng.integers(0, 2, n), "u": rng.random(n)}).with_columns(
        pl.when(pl.col("u") < 0.2).then(None).otherwise(pl.col("opp")).alias("opp_prev_last_fail"))
    out = rj.opponent_next_game(f)
    g = f.filter((pl.col("gap") == 1) & pl.col("opp_prev_last_fail").is_not_null())
    ref = rj.next_game(g, ["prev_fail", "opp_prev_last_fail"], [{"prev_fail": 1.0, "opp_prev_last_fail": -1.0}])
    assert out["n"] == g.height < f.filter(pl.col("opp_prev_last_fail").is_not_null()).height
    assert out["opp_prev_last_fail"] == pytest.approx(ref["opp_prev_last_fail"]) and out["test_0"] == pytest.approx(ref["test_0"])


def test_cost_arithmetic() -> None:
    c = rj.cost(hit_shift=(-0.05, 0.02), fa_shift=(-0.014, 0.007), post=pl.DataFrame({"game_id": ["a", "a", "b"], "team": "X", "signal": [True, False, False],
                                                                                    "kind": ["foul", "foul", "oob"], "season": "2021-22"}),
                ftp=0.8, ppp=1.1, win_slope=0.09, teams=30)
    # one incorrect call (a foul) in two post-failure team-games: 0.5 per team-game; value 2 x 0.8 = 1.6
    assert c["incorrect_per_tg"] == 0.5 and c["value"] == pytest.approx(1.6)
    assert c["extra_misses"] == pytest.approx(0.05 * 0.5) and c["points"] == pytest.approx(0.025 * 1.6)
    assert c["avoided_fa"] == pytest.approx(0.014 * 1.0)  # two correct calls over two team-games
    assert c["per_team_season_games"] == pytest.approx(2 / 1 / 30)


def test_season_experience_counts_earlier_games_of_the_season_only() -> None:
    pn = pl.DataFrame({"coach_id": [1, 1, 1, 1, 2], "season": ["2021-22", "2021-22", "2021-22", "2022-23", "2021-22"],
                       "game_id": ["a", "b", "c", "d", "a"], "date": [date(2021, 10, 20), date(2021, 10, 22), date(2021, 10, 25), date(2022, 10, 20), date(2021, 10, 20)],
                       "seq": [1, 1, 1, 1, 1], "n": [2, 0, 1, 3, 1]})
    e = rj.season_experience(pn).sort("coach_id", "game_id")
    assert e["exp_s"].to_list() == [0, 2, 2, 0, 0]


def test_experience_terms_center_the_log_and_split_by_tercile() -> None:
    el = pl.DataFrame({"prev_fail": [1, 0, 1, 0, 1, 0], "exp_n": [0, 5, 10, 20, 40, 80]})
    x, cuts = rj.experience_terms(el, "exp_n")
    lx = np.log1p(np.array([0, 5, 10, 20, 40, 80]))
    assert x["lx"].to_numpy() == pytest.approx(lx - lx.mean())
    assert x["pf_lx"].to_list() == pytest.approx((x["lx"] * x["prev_fail"]).to_list())
    assert x["tercile"].to_list() == [1, 1, 2, 2, 3, 3]
    assert x["pf_t1"].to_list() == [1, 0, 0, 0, 0, 0] and x["pf_t3"].to_list() == [0, 0, 0, 0, 1, 0] and x["t2"].to_list() == [0, 0, 1, 1, 0, 0]
    y, _ = rj.experience_terms(el, "exp_n", cuts)  # given cut points are reused
    assert y["tercile"].to_list() == x["tercile"].to_list()
    z, _ = rj.experience_terms(el.with_columns(pl.Series("exp_n", [0, None, 10, 20, 40, 80])), "exp_n", cuts)
    assert z["tercile"].to_list() == [1, None, 2, 2, 3, 3] and z["pf_t3"][1] is None


def test_recent_previous_takes_an_earlier_challenge_in_the_game_over_the_previous_game() -> None:
    tr = pl.DataFrame({"tid": [1, 2, 3, 4], "n_prior": [0, 1, 1, 0], "won_prior": [0, 1, 1, 0], "prev_won": [False, False, None, None]})
    out = rj.recent_previous(tr)
    assert out["prev_won"].to_list() == [False, True, True, None]
    other = rj.recent_previous(pl.DataFrame({"tid": [1, 2, 3], "n_prior": [1, 2, 2], "won_prior": [0, 2, 1], "prev_won": [True, False, True]}))
    assert other["prev_won"].to_list() == [False, True, None]


def test_states_keep_trials_without_a_previous_challenge_as_the_reference() -> None:
    tr = trials().with_columns(pl.lit(1).alias("game_id"))
    pn = pl.DataFrame({"coach_id": list(range(20)), "game_id": [1] * 20, "gi": list(range(20))})
    x = rj.states(tr, pn)
    assert x.height == tr.height
    none = x.filter(pl.col("prev") == "none")
    assert none["prev_fail"].sum() == 0 and none["prev_succ"].sum() == 0
    assert (x.filter(pl.col("prev") == "fail")["prev_fail"] == 1).all() and (x.filter(pl.col("prev") == "success")["prev_succ"] == 1).all()
    assert x.select((pl.col("lgi") == (pl.col("coach_id").cast(pl.Float64)).log1p()).all()).item()


def test_gap_bins_split_the_previous_failure_by_games_since() -> None:
    el = pl.DataFrame({"prev_fail": [1, 1, 0, 1, 0], "gap": [1, 2, 3, 5, 9]})
    x = rj.gap_bins(el, [("g1", 1, 1), ("g2", 2, 3), ("g4", 4, 999)])
    assert x["g1"].to_list() == [1, 0, 0, 0, 0] and x["g2"].to_list() == [0, 1, 1, 0, 0] and x["g4"].to_list() == [0, 0, 0, 1, 1]
    assert x["pf_g1"].to_list() == [1, 0, 0, 0, 0] and x["pf_g2"].to_list() == [0, 1, 0, 0, 0] and x["pf_g4"].to_list() == [0, 0, 0, 1, 0]


def _direction_panel(fail_effect: float, seed: int = 3) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = 4000
    coach = rng.integers(0, 30, n)
    fail = rng.random(n) < 0.4
    p = 0.45 - fail_effect * fail
    return pl.DataFrame({"coach_id": coach, "season": rng.choice(["2021-22", "2022-23"], n), "fail_1": fail.astype(int),
                         "succ_1": (~fail).astype(int), "any_ch": (rng.random(n) < p).astype(int)})


def test_direction_surplus_is_the_permutation_expectation_minus_the_rate_after_a_failure() -> None:
    f = pl.DataFrame({"coach_id": [1] * 6, "season": ["a", "a", "a", "b", "b", "b"], "fail_1": [1, 0, 0, 1, 1, 0],
                      "succ_1": [0, 1, 1, 0, 0, 1], "any_ch": [0, 1, 1, 1, 0, 1]})
    r = rj.direction_surplus(f, 0, np.random.default_rng(0))
    # three failures: r = (0 + 1 + 0) / 3; permutation expectation: (1 x 2/3 + 2 x 2/3) / 3
    assert r["coaches"] == 1
    assert r["by_coach"]["s"][0] == pytest.approx(2 / 3 - 1 / 3)


def test_direction_surplus_detects_fewer_challenges_after_a_failure_and_not_without() -> None:
    hit = rj.direction_surplus(_direction_panel(0.25), 199, np.random.default_rng(1))
    assert hit["mean_s"] > 0.1 and hit["perm_p"] < 0.01 and hit["wilcoxon_p"] < 0.01
    null = rj.direction_surplus(_direction_panel(0.0), 199, np.random.default_rng(1))
    assert abs(null["mean_s"]) < 0.05 and null["perm_p"] > 0.01


def test_miss_panel_marks_the_previous_and_next_game_with_a_published_miss() -> None:
    # coach 1 plays games a-d; a and c have L2M reports, a with an unchallenged incorrect call (a miss), c without
    pn = pl.DataFrame({"coach_id": [1, 1, 1, 1], "season": ["2021-22"] * 4, "game_id": ["a", "b", "c", "d"], "gi": [0, 1, 2, 3]})
    tr = pl.DataFrame({"coach_id": [1, 1, 1], "game_id": ["a", "a", "c"], "signal": [True, False, True], "challenged": [False, False, True]})
    x = rj.miss_panel(pn, tr, {"a", "c"}).sort("gi")
    assert x["report"].to_list() == [1, 0, 1, 0] and x["miss"].to_list() == [1, 0, 0, 0]
    assert x["prev_report"].to_list() == [None, 1, 0, 1] and x["prev_miss"].to_list() == [None, 1, 0, 0]
    assert x["next_report"].to_list() == [0, 1, 0, None] and x["next_miss"].to_list() == [0, 0, 0, None]


def test_direction_test_permutes_each_coach_season_on_its_own() -> None:
    """Two coach-seasons of the same length get different permutations (a seeded shuffle over groups repeats one)."""
    n = 40
    x = pl.DataFrame({"g": ["a"] * n + ["b"] * n, "v": list(range(n)) * 2}).with_columns(pl.Series("_u", np.random.default_rng(1).random(2 * n)))
    y = x.with_columns(pl.col("v").sort_by("_u").over("g").alias("p"))
    assert y.filter(pl.col("g") == "a")["p"].to_list() != y.filter(pl.col("g") == "b")["p"].to_list()
    assert sorted(y.filter(pl.col("g") == "b")["p"].to_list()) == list(range(n))
