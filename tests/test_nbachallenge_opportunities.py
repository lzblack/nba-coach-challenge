"""Tests for nbachallenge.opportunities and nbachallenge.panel: L2M challenge opportunities (trials), eligibility,
previous outcomes and covariates; the coach-game panel."""

from datetime import date

import polars as pl

from nbachallenge import opportunities as o
from nbachallenge import panel

G = "0022100001"


def cand(rows: list[dict]) -> pl.DataFrame:
    base = {"game_id": G, "season": "2021-22", "period": 4, "clock_sec": 60.0, "rating": "CC", "call_type": "Foul: Personal",
            "cp": "A Bee", "team": "AAA", "difficulty": "Observable", "comment": "", "challenge": False, "kind": "foul"}
    return pl.DataFrame([base | r for r in rows])


def chal(rows: list[dict]) -> pl.DataFrame:
    base = {"game_id": G, "season": "2021-22", "period": 4, "sec": 60.0, "team": "AAA", "won": False, "kind": "foul"}
    return pl.DataFrame([base | r for r in rows])


# challenge kinds

def test_kind_takes_the_log_type_then_the_play_by_play_type() -> None:
    ch = pl.DataFrame({"challenger": ["AAA", "BBB", "AAA", None], "ctype": ["foul", "unknown", "gt_bi", "foul"],
                       "ctype_pbp": ["oob", "oob", "foul", "foul"]})
    out = o.with_kind(ch)
    assert out.select("team", "kind").rows() == [("AAA", "foul"), ("BBB", "oob"), ("AAA", "foul")]


# trials

def test_coarse_subtype_takes_challenged_plays_from_the_log_and_others_from_l2m() -> None:
    df = pl.DataFrame({"challenged": [False, False, False, True, True, True, True, True],
                       "call_type": ["Foul: Shooting", "Foul: Offensive Charge", "Turnover: Out of Bounds", "Foul: Shooting", None, None, None, None],
                       "initial_call": [None, None, None, "Offensive Foul", "Defensive Foul", "Home Team Possession", "Loose Ball Foul", None],
                       "kind": ["foul", "foul", "oob", "foul", "foul", "oob", "foul", "foul"]})
    assert df.select(o.coarse_subtype()).to_series().to_list() == ["defensive", "offensive", "out_of_bounds", "offensive", "defensive",
                                                                    "out_of_bounds", "loose_ball", "defensive"]


def test_subtype_of_a_call() -> None:
    s = pl.Series(["Foul: Shooting", "Foul: Personal", "Foul: Loose Ball", "Foul: Offensive", "Foul: Offensive Charge",
                   "Turnover: Out of Bounds", "Foul: Personal Take", None])
    assert pl.select(o.subtype(pl.lit(s))).to_series().to_list() == [
        "shooting", "personal", "loose_ball", "offensive", "offensive", "out_of_bounds", "other_foul", "unknown"]


def test_rows_at_a_challenge_clock_or_citing_a_challenge_are_not_unchallenged_trials() -> None:
    l2 = cand([{"clock_sec": 60.5}, {"clock_sec": 58.0}, {"clock_sec": 40.0, "challenge": True}, {"clock_sec": 30.0, "rating": "IC"}])
    c = chal([{"sec": 60.0, "won": False}])
    near = o.near_rows(l2, c)
    un = o.unchallenged(l2, near)
    assert un.select("clock_sec", "signal", "challenged").rows() == [(58.0, False, False), (30.0, True, False)]
    assert near["rid"].to_list() == [0]


def test_a_separate_call_next_to_a_challenge_stays_an_opportunity() -> None:
    failed = chal([{"sec": 94.0, "won": False, "kind": "oob"}])
    l2 = cand([{"clock_sec": 95.5, "rating": "IC"}, {"clock_sec": 94.2, "team": "BBB"}, {"clock_sec": 94.1, "kind": "oob"}])
    assert o.near_rows(l2, failed)["rid"].to_list() == [2]  # a foul 1.5 s earlier and the opponent's foul are other calls
    won = chal([{"sec": 10.1, "won": True, "kind": "foul"}])
    l2 = cand([{"clock_sec": 11.3, "rating": "IC"}, {"clock_sec": 10.4, "team": "BBB"}])
    assert o.near_rows(l2, won)["rid"].to_list() == [1]  # the report grades the corrected call correct, for either team
    l2 = cand([{"clock_sec": 10.1}, {"clock_sec": 10.9, "challenge": True}])
    assert o.near_rows(l2, won)["rid"].to_list() == [1]  # the row that cites the challenge is the challenged play


def test_window_challenges_are_trials_with_signal_from_the_outcome() -> None:
    l2 = cand([{"clock_sec": 60.0, "difficulty": "Observable", "call_type": "Turnover: Out of Bounds", "kind": "oob"}])
    c = chal([{"won": True, "kind": "other"}, {"sec": 300.0}, {"period": 5, "sec": 100.0, "kind": "oob"}, {"period": 5, "sec": 200.0},
              {"season": "2020-21", "game_id": "0022000001", "period": 5, "kind": "oob"}])
    t = o.challenged(c, o.near_rows(l2, c))
    assert t.select("clock_sec", "period", "signal", "challenged", "kind", "kind_l2m", "difficulty", "call_type").rows() == [
        (60.0, 4, True, True, "other", "oob", "Observable", "Turnover: Out of Bounds"), (100.0, 5, False, True, "oob", None, None, None)]


def test_availability_counts_earlier_challenges_and_the_second_challenge_rule() -> None:
    tr = pl.DataFrame({"tid": [0, 1, 2, 3], "game_id": [G, G, "0022300001", "0022300001"], "season": ["2021-22", "2021-22", "2023-24", "2023-24"],
                       "team": "AAA", "period": [4, 4, 4, 4], "clock_sec": [50.0, 59.0, 50.0, 30.0], "challenged": False})
    c = pl.concat([chal([{"sec": 60.0, "won": True}]),
                   chal([{"game_id": "0022300001", "season": "2023-24", "period": 2, "won": True},
                         {"game_id": "0022300001", "season": "2023-24", "sec": 40.0, "won": False}])])
    out = o.availability(tr, c).sort("tid")
    assert out.select("n_prior", "won_prior", "ch_left").rows() == [(1, 1, False), (1, 1, False), (1, 1, True), (2, 1, False)]


def test_a_second_challenge_within_a_second_of_the_first_counts_the_first() -> None:
    tr = pl.DataFrame({"tid": [0, 1], "game_id": "0022300410", "season": "2023-24", "team": "AAA", "period": 4, "clock_sec": [1.5, 0.4], "challenged": True})
    c = chal([{"game_id": "0022300410", "season": "2023-24", "sec": 1.5, "won": True}, {"game_id": "0022300410", "season": "2023-24", "sec": 0.4, "won": False}])
    assert o.availability(tr, c).sort("tid")["n_prior"].to_list() == [0, 1]


def test_a_challenge_made_is_eligible_whatever_the_count() -> None:
    tr = pl.DataFrame({"tid": [0, 1], "game_id": G, "season": "2021-22", "team": "AAA", "period": 4, "clock_sec": [30.0, 30.0],
                       "challenged": [True, False]})
    c = chal([{"sec": 60.0, "won": False}, {"sec": 30.0, "won": False}])
    assert o.availability(tr, c).sort("tid")["ch_left"].to_list() == [True, False]


def test_timeouts_left_apply_game_quarter_late_and_overtime_limits() -> None:
    to = pl.DataFrame({"game_id": G, "team": "AAA", "period": [1, 2, 3, 4, 4, 4, 5], "sec": [100.0, 100.0, 100.0, 500.0, 170.0, 61.0, 250.0]})
    tr = pl.DataFrame({"tid": [0, 1, 2, 3, 4], "game_id": G, "team": ["AAA", "AAA", "AAA", "BBB", "AAA"], "period": [4, 4, 4, 4, 5],
                       "clock_sec": [190.0, 120.0, 60.0, 60.0, 100.0], "challenged": False})
    out = o.timeouts_left(tr, to).sort("tid")
    # the 4th's first two timeouts (500 s, 170 s) are its mandatory ones: only the one at 61 s counts against the two
    # allowed after them. 190 s: 4 used (7-4=3, 4-1=3, 2-0=2) -> 2; 120 s: 5 used -> min(2, 2, 2) = 2; 60 s: 6 used ->
    # min(1, 1, 1) = 1; other team 2; overtime 2 - 1 = 1
    assert out["to_left"].to_list() == [2, 2, 1, 2, 1]


def test_the_late_limit_starts_after_the_second_mandatory_timeout_of_either_team() -> None:
    """NBA Rule 5, Section VI(a): two team timeouts after the later of the 4th's three-minute mark and its second
    mandatory timeout, which is the period's second timeout, whichever team is charged."""
    to = pl.DataFrame({"game_id": G, "team": ["BBB", "AAA", "AAA", "AAA"], "period": 4, "sec": [400.0, 162.0, 90.0, 40.0]})
    tr = pl.DataFrame({"tid": [0, 1, 2], "game_id": G, "team": "AAA", "period": 4, "clock_sec": [100.0, 60.0, 30.0], "challenged": False})
    assert o.timeouts_left(tr, to).sort("tid")["to_left"].to_list() == [2, 1, 0]


def test_a_refunded_timeout_is_not_used() -> None:
    """A successful first challenge returns its timeout unless that timeout was one of the period's two mandatory ones
    (Rule 14, Section V(b)); a second challenge's timeout is never returned."""
    to = pl.DataFrame({"game_id": G, "team": ["BBB", "BBB", "AAA", "AAA"], "period": 4, "sec": [500.0, 400.0, 150.0, 100.0]})
    ch = pl.DataFrame({"game_id": G, "team": "AAA", "period": 4, "sec": [150.4, 100.0], "won": [True, True]})
    out = o.refunded(to, ch)
    assert out["refunded"].to_list() == [False, False, True, False]
    tr = pl.DataFrame({"tid": [0], "game_id": G, "team": "AAA", "period": 4, "clock_sec": [60.0], "challenged": False})
    assert o.timeouts_left(tr, out)["to_left"].to_list() == [1] and o.timeouts_left(tr, to)["to_left"].to_list() == [0]
    first = pl.DataFrame({"game_id": G, "team": ["AAA"], "period": 4, "sec": [500.0]})  # the period's first timeout: mandatory
    assert o.refunded(first, pl.DataFrame({"game_id": G, "team": "AAA", "period": 4, "sec": [500.0], "won": [True]}))["refunded"].to_list() == [False]
    ot = first.with_columns(pl.lit(5).alias("period"))  # no mandatory timeouts in overtime
    assert o.refunded(ot, pl.DataFrame({"game_id": G, "team": "AAA", "period": 5, "sec": [500.0], "won": [True]}))["refunded"].to_list() == [True]
    lost = pl.DataFrame({"game_id": G, "team": "AAA", "period": 4, "sec": [150.0], "won": [False]})
    assert not o.refunded(to, lost)["refunded"].any()


def test_a_timeout_earlier_than_the_call_counts_and_one_at_its_clock_does_not() -> None:
    """Philadelphia's seventh timeout at 3.3 s, the call at 2.3 s, counts; a timeout at
    the call's clock (within 0.15 s) follows the whistle; one after the call never counts."""
    to = pl.DataFrame({"game_id": G, "team": "AAA", "period": [1, 1, 2, 2, 3, 3, 4], "sec": [100.0, 90.0, 100.0, 90.0, 100.0, 90.0, 3.3]})
    tr = pl.DataFrame({"tid": [0, 1, 2], "game_id": G, "team": "AAA", "period": 4, "clock_sec": [2.3, 3.2, 4.0], "challenged": False})
    assert o.timeouts_left(tr, to).sort("tid")["to_left"].to_list() == [0, 1, 1]


def test_a_challenge_does_not_count_the_timeout_that_initiated_it() -> None:
    """Challenged and unchallenged calls count timeouts alike; a challenged call leaves out the counted timeout nearest
    its clock within 1.5 s, its own timeout logged at an earlier clock."""
    to = pl.DataFrame({"game_id": G, "team": ["AAA", "AAA", "AAA", "BBB"], "period": 4, "sec": [500.0, 30.0, 29.5, 30.0]})
    tr = pl.DataFrame({"tid": [0, 1, 2, 3], "game_id": G, "team": ["AAA", "AAA", "BBB", "BBB"], "period": 4, "clock_sec": [30.2, 30.2, 30.0, 70.0],
                       "challenged": [True, False, True, True]})
    # timeouts at 30.0 and 29.5 follow the call at 30.2; only 500 s counts, challenged or not
    assert o.timeouts_left(tr, to).sort("tid")["to_left"].to_list() == [2, 2, 2, 2]
    to2 = pl.DataFrame({"game_id": G, "team": ["AAA", "BBB", "AAA"], "period": 4, "sec": [500.0, 300.0, 151.0]})
    tr2 = pl.DataFrame({"tid": [0, 1], "game_id": G, "team": "AAA", "period": 4, "clock_sec": 150.2, "challenged": [True, False]})
    # the timeout at 151.0 is 0.8 s earlier: the challenge's own timeout for the challenged call, a used one otherwise
    assert o.timeouts_left(tr2, to2).sort("tid")["to_left"].to_list() == [2, 1]
    assert o.timeouts_left(tr2.drop("challenged"), to2).sort("tid")["to_left"].to_list() == [1, 1]  # no column: unchallenged


def test_margin_just_before_the_call() -> None:
    sc = o.score_keys(pl.DataFrame({"game_id": G, "order_index": [1, 2, 3], "period": [4, 4, 4], "sec": [90.0, 60.0, 60.0],
                                    "sh": [100, 102, None], "sa": [98, None, 99]}))
    teams = pl.DataFrame({"game_id": [G], "home": ["AAA"], "away": ["BBB"]})
    tr = pl.DataFrame({"tid": [0, 1, 2], "game_id": G, "team": ["AAA", "BBB", "AAA"], "period": [4, 4, 4], "clock_sec": [60.0, 60.0, 30.0]})
    out = o.margin_at(tr, sc, teams).sort("tid")
    # at 60.0 the rows at 60.0 (key 3940) come after the call's key 3939.95: the score is 100-98
    assert out["margin"].to_list() == [2, -2, 3]


def test_penalty_busy_sequence_and_late_flags() -> None:
    ev = pl.DataFrame({"game_id": G, "period": [4, 4, 4, 4, 4, 4], "es": [500.0, 400.0, 300.0, 200.0, 65.0, 62.0],
                       "eteam": "AAA", "is_foul": True, "sub_type": ["Personal", "Shooting", "Personal", "Offensive", "Loose Ball", "Personal"]})
    tr = pl.DataFrame({"tid": [0, 1], "game_id": G, "team": "AAA", "period": 4, "clock_sec": [61.0, 25.0], "kind": ["foul", "oob"],
                       "margin": [-1, 2]})
    out = o.conditions(tr, ev).sort("tid")
    # five team fouls before each call (the offensive foul is left out), two of them in the last two minutes: in the
    # penalty; the 10 s before 61 s hold two events (a busy sequence), the 10 s before 25 s none
    assert out.select("busy", "tf_before", "tf_last2", "pen", "pen_foul", "busy2", "last30", "behind").rows() == [
        (2, 5, 2, 1, 1, 1, 0, 1), (0, 5, 2, 1, 0, 0, 1, 0)]


def test_opponent_outcomes_earlier_in_the_same_game() -> None:
    tr = pl.DataFrame({"tid": [0, 1], "game_id": G, "team": "AAA", "period": 4, "clock_sec": [30.0, 100.0]})
    c = chal([{"team": "BBB", "sec": 50.0, "won": False}, {"team": "AAA", "sec": 80.0, "won": False}])
    out = o.opponent_now(tr, c).sort("tid")
    assert out.select("opp_fail_now", "opp_won_now").rows() == [(1, 0), (0, 0)]


# the coach-game panel

def test_panel_previous_and_next_outcomes_lags_and_opponent() -> None:
    tg = pl.DataFrame({"game_id": ["g1", "g2", "g3", "g4", "g1", "g5"], "team": ["AAA", "AAA", "AAA", "AAA", "BBB", "AAA"],
                       "coach_id": [10, 10, 10, 10, 20, 10], "season": ["2021-22"] * 5 + ["2022-23"],
                       "date": [date(2021, 10, d) for d in (20, 22, 24, 26, 20)] + [date(2022, 10, 20)],
                       "seq": [0, 1, 2, 3, 0, 0]})
    ch = pl.DataFrame({"game_id": ["g1", "g1", "g1", "g3", "g4", "g5"], "team": ["AAA", "AAA", "BBB", "AAA", "AAA", "AAA"],
                       "period": [1, 3, 2, 2, 4, 1], "sec": [100.0, 50.0, 10.0, 30.0, 10.0, 5.0],
                       "won": [True, False, False, True, False, True]})
    pn = panel.coach_games(ch, tg).filter(pl.col("coach_id") == 10).sort("season", "date")
    assert pn.select("game_id", "n", "n_fail", "prev_won", "lead_won", "gap", "fail_1", "succ_1", "fail_2", "opp_prev_fail", "exp_n").rows() == [
        ("g1", 2, 1, None, True, None, None, None, None, None, 0),
        ("g2", 0, 0, False, True, 1, 1, 0, None, 1, 2),       # g1's last challenge failed; next challenge (g3) won
        ("g3", 1, 0, False, False, 2, 0, 0, 1, 1, 2),
        ("g4", 1, 1, True, None, 1, 0, 1, 0, None, 3),        # season ends: no next challenge; the opponent did not challenge in g3
        ("g5", 1, 0, None, None, None, None, None, None, None, 4)]


def test_panel_opponent_any_and_last_failure() -> None:
    tg = pl.DataFrame({"game_id": ["g1", "g1", "g2"], "team": ["AAA", "BBB", "AAA"], "coach_id": [10, 20, 10], "season": "2021-22",
                       "date": [date(2021, 10, 20), date(2021, 10, 20), date(2021, 10, 22)], "seq": [0, 0, 1]})
    ch = pl.DataFrame({"game_id": ["g1", "g1", "g1"], "team": ["AAA", "BBB", "BBB"], "period": [1, 2, 4], "sec": [10.0, 30.0, 5.0],
                       "won": [True, False, True]})
    pn = panel.coach_games(ch, tg).filter(pl.col("game_id") == "g2")
    assert pn.select("opp_prev_fail", "opp_prev_last_fail").row(0) == (1, 0)


def test_final_scores_possessions_and_window_free_throws() -> None:
    s = pl.DataFrame({"game_id": G, "order_index": [1, 2, 3], "sh": [10, None, 12], "sa": [8, 9, None]})
    x = pl.DataFrame({"game_id": G, "is_free_throw": [True, True, True, False], "period": [4, 4, 2, 4], "sec": [100.0, 50.0, 10.0, 5.0],
                      "description": ["Free Throw 1 of 2", "MISS Free Throw", "Free Throw", ""], "poss": [3, 4, 2, 5]})
    assert o.final_scores(s, x).row(0) == (G, 12, 9, 5, 1, 2)


def test_panel_history_is_null_in_a_coach_season_with_an_undated_game() -> None:
    """Game ids do not run in date order (2026-27: Atlanta's 0022600085 on 2026-10-21
    came before 0022600025 on 2026-11-06), so where a coach-season has a game without a date the order of its games is
    unknown and every column built from that order is null; the game's own counts stay."""
    tg = pl.DataFrame({"game_id": ["0022600085", "0022600025", "0022600030", "0022600090"], "team": ["AAA", "AAA", "AAA", "BBB"],
                       "coach_id": [10, 10, 10, 20], "season": "2026-27",
                       "date": pl.Series([date(2026, 10, 21), date(2026, 11, 6), None, date(2026, 10, 22)], dtype=pl.Date),
                       "seq": [0, 1, 2, 0]})
    ch = pl.DataFrame({"game_id": ["0022600025", "0022600085"], "team": ["AAA", "AAA"], "period": [1, 1], "sec": [10.0, 10.0], "won": [False, True]})
    pn = panel.coach_games(ch, tg).sort("coach_id", "game_id")
    hist = ["prev_won", "prev_gid", "lead_won", "gap", "fail_1", "succ_1", "opp_prev_fail", "opp_prev_last_fail", "exp_n"]
    a = pn.filter(pl.col("coach_id") == 10)
    assert a["n"].to_list() == [1, 0, 1] and all(a[c].null_count() == 3 for c in hist)
    assert pn.filter(pl.col("coach_id") == 20)["exp_n"].to_list() == [0]
    assert a["order_known"].to_list() == [False] * 3 and pn.filter(pl.col("coach_id") == 20)["order_known"].to_list() == [True]


def test_previous_outcome_is_unknown_where_the_order_of_games_is() -> None:
    """A trial whose coach-season has an undated game has no previous outcome, not "none" (no earlier challenge)."""
    tr = pl.DataFrame({"prev_won": [None, True, False, None, None], "order_known": [True, True, True, False, None]})
    assert tr.select(o.previous_outcome())["prev"].to_list() == ["none", "success", "fail", None, "none"]


def test_panel_previous_game_is_always_earlier() -> None:
    """Every prev_gid is a game of the same coach and season dated before the row's game, even when game ids run
    against the dates."""
    tg = pl.DataFrame({"game_id": ["0022600085", "0022600025", "0022600099"], "team": "AAA", "coach_id": 10, "season": "2026-27",
                       "date": [date(2026, 10, 21), date(2026, 11, 6), date(2026, 11, 8)], "seq": [0, 1, 2]})
    ch = pl.DataFrame({"game_id": ["0022600025", "0022600085"], "team": ["AAA", "AAA"], "period": [1, 1], "sec": [10.0, 10.0], "won": [False, True]})
    pn = panel.coach_games(ch, tg)
    assert pn.sort("date").select("game_id", "prev_gid", "prev_won").rows() == [
        ("0022600085", None, None), ("0022600025", "0022600085", True), ("0022600099", "0022600025", False)]
    assert panel.later_previous(pn).height == 0
    bad = pn.with_columns(pl.when(pl.col("game_id") == "0022600085").then(pl.lit("0022600025")).otherwise(pl.col("prev_gid")).alias("prev_gid"))
    assert panel.later_previous(bad)["game_id"].to_list() == ["0022600085"]


def test_week_of_season() -> None:
    pn = pl.DataFrame({"season": ["a", "a", "a"], "date": [date(2021, 10, 19), date(2021, 10, 25), date(2021, 10, 26)]})
    assert panel.with_week(pn)["week"].to_list() == [0, 0, 1]


# check 21: L2M grades of challenged calls against the replay ruling

def test_grade_agreement_takes_the_challengers_row_at_the_clock() -> None:
    l2 = cand([{"clock_sec": 60.0, "team": "BBB", "rating": "IC"},  # the other team's row at the clock: ignored
               {"clock_sec": 60.5, "rating": "CC"},  # the challenger's row: graded correct, challenge lost: agree
               {"clock_sec": 30.0, "rating": "CC"},  # challenge won but graded correct: disagree
               {"clock_sec": 100.0, "rating": "IC"}])  # no challenge here
    c = chal([{"sec": 60.0, "won": False}, {"sec": 30.0, "won": True}, {"sec": 10.0, "won": True}, {"sec": 300.0}])
    g = o.grade_agreement(l2, c)
    assert g.sort("csec").select("csec", "won", "rating", "agree").rows() == [
        (10.0, True, None, None), (30.0, True, "CC", False), (60.0, False, "CC", True)]


def test_grade_agreement_summary_by_outcome() -> None:
    g = pl.DataFrame({"won": [True, True, True, False, False], "rating": [None, "IC", "CC", "CC", None],
                      "agree": [None, True, False, True, None]})
    s = o.agreement_summary(g)
    assert s.sort("won").rows(named=True) == [
        {"won": False, "n": 2, "with_row": 1, "share_with_row": 0.5, "agree": 1.0},
        {"won": True, "n": 3, "with_row": 2, "share_with_row": 2 / 3, "agree": 0.5}]


# check 20: does a successful challenge decide whether a game has a report?

def _scores(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["game_id", "period", "sec", "sh", "sa"], orient="row")


def test_qualification_and_dependence_on_a_successful_challenge() -> None:
    sc = _scores([("g1", 4, 300.0, 100, 90), ("g1", 4, 100.0, 100, 97),  # close at 1:40, after the success at 1:50
                  ("g2", 4, 300.0, 100, 98), ("g2", 4, 50.0, 102, 98),   # within 3 entering the window: qualified before the challenge
                  ("g3", 4, 300.0, 100, 90), ("g3", 4, 60.0, 102, 90),   # never close; a success in the window
                  ("g4", 4, 130.0, 100, 100), ("g4", 5, 200.0, 104, 100)])  # tied entering the window; no challenge
    ch = pl.DataFrame({"game_id": ["g1", "g2", "g3", "g3"], "period": [4, 4, 4, 2], "sec": [110.0, 100.0, 90.0, 90.0],
                       "won": [True, True, True, True]})
    q = o.qualification(sc, ch).sort("game_id")
    assert q.select("game_id", "qualifies", "success_in_window", "may_depend").rows() == [
        ("g1", True, True, True), ("g2", True, True, False), ("g3", False, True, True), ("g4", True, False, False)]


def test_qualification_counts_overtime_and_ignores_failed_challenges() -> None:
    sc = _scores([("g5", 4, 300.0, 100, 90), ("g5", 4, 0.0, 100, 90), ("g5", 5, 100.0, 101, 100)])  # close only in overtime
    ch = pl.DataFrame({"game_id": ["g5"], "period": [4], "sec": [30.0], "won": [False]})
    q = o.qualification(sc, ch)
    assert q.select("qualifies", "success_in_window", "may_depend").rows() == [(True, False, False)]


# check 26: trials after the head coach was ejected

def test_after_ejection_flags_the_teams_later_trials_only() -> None:
    tr = pl.DataFrame({"game_id": ["g", "g", "g", "g", "h"], "team": ["AAA", "AAA", "AAA", "BBB", "AAA"],
                       "period": [4, 4, 5, 4, 4], "clock_sec": [100.0, 30.0, 200.0, 20.0, 10.0], "coach_id": [7, 7, 7, 8, 7]})
    ej = pl.DataFrame({"game_id": ["g", "g"], "period": [4, 4], "sec": [60.0, 50.0], "person_id": [7, 99]})  # 99 is not a head coach
    assert o.after_ejection(tr, ej).to_list() == [False, True, True, False, False]


def test_window_is_the_last_two_minutes_of_the_fourth_and_of_each_overtime() -> None:
    """The L2M reports grade only the last two minutes of an overtime."""
    x = pl.DataFrame({"period": [3, 4, 4, 5, 5, 6], "sec": [30.0, 150.0, 100.0, 200.0, 90.0, 10.0]})
    assert x.select(o.in_window())["period"].to_list() == [False, False, True, False, True, True]


def test_sample_types_untyped_challenges_from_the_l2m_row_by_default() -> None:
    """A window challenge without a call type takes the kind of the L2M
    row at its clock; one with neither stays out; kind_col="kind" gives the typed-only sample."""
    tr = pl.DataFrame({"coach_id": [1, 1, 1, 1], "season": ["2023-24"] * 4, "ch_left": [True] * 4, "to_left": [1] * 4,
                       "kind": ["foul", "other", "other", "oob"], "kind_l2m": [None, "foul", None, "foul"]})
    assert o.sample(tr, ["2023-24"], timeout=True)["kind"].to_list() == ["foul", "foul", "oob"]
    assert o.sample(tr, ["2023-24"], timeout=True, kind_col="kind")["kind"].to_list() == ["foul", "oob"]


def test_unreversible_misses_leave_the_unchallenged_trials() -> None:
    """Graded-incorrect fouls whose correct call is worse for the team are not missed opportunities;
    the list is hand-coded from the L2M comments in unreversible_misses.csv."""
    un = pl.DataFrame({"game_id": ["0022000909", "0022000909", "0022000001"], "period": [4, 4, 4], "clock_sec": [21.6, 30.0, 21.6],
                       "team": ["UTA", "UTA", "UTA"], "call_type": ["Foul: Personal"] * 3, "signal": [True, True, True]})
    out = o.drop_unreversible(un)
    assert out["clock_sec"].to_list() == [30.0, 21.6] and out["game_id"].to_list() == ["0022000909", "0022000001"]
    table = o.unreversible()
    assert table.height == 6 and table["call_type"].str.starts_with("Foul:").all()


def test_an_unchallenged_foul_must_be_a_foul_called_on_the_team() -> None:
    """The report's player is not always the one charged (Gafford, 0022001012: the whistle was on Indiana), and it lists
    a non-call as a call once (0021900006): an unchallenged foul stays only with a foul by the team in the play-by-play
    within 3 s; challenged calls and out-of-bounds calls stay."""
    tr = pl.DataFrame({"tid": [0, 1, 2, 3, 4], "game_id": G, "team": "AAA", "period": [4, 4, 4, 4, 5], "clock_sec": [60.0, 30.0, 30.0, 30.0, 60.0],
                       "kind": ["foul", "foul", "oob", "foul", "foul"], "challenged": [False, False, False, True, False]})
    ev = pl.DataFrame({"game_id": G, "period": 4, "es": [62.0, 30.0], "eteam": ["AAA", "BBB"], "is_foul": [True, True], "sub_type": "Personal"})
    assert o.called_on_team(tr, ev)["tid"].to_list() == [0, 2, 3]


def test_home_side_marks_the_team_that_plays_at_home() -> None:
    tr = pl.DataFrame({"game_id": ["g1", "g1", "g2"], "team": ["AAA", "BBB", "BBB"]})
    teams = pl.DataFrame({"game_id": ["g1", "g2"], "home": ["AAA", "BBB"], "away": ["BBB", "CCC"]})
    assert o.home_side(tr, teams).rows() == [("g1", "AAA", 1), ("g1", "BBB", 0), ("g2", "BBB", 1)]
