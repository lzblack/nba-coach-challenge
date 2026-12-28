"""Tests for nbachallenge.audit: the counts of each step add up to the tables, on synthetic rows."""

from datetime import date

import polars as pl
import pytest

from nbachallenge import audit as a
from nbachallenge import data as d

G = "0022300001"


def test_every_file_the_pipeline_reads_is_checked() -> None:
    pins = d.load_pins()
    used = a.files_used(pins)
    assert {(g, n) for g, _, names in used for n in names} <= {(g, n) for g, names in pins.items() for n in names}
    assert sum(len(n) for g, _, n in used if g == "hoopr") == len(pins["hoopr"]) and len(used[-1][2]) == 14


def pbp(rows: list[dict]) -> pl.DataFrame:
    base = {"game_id": G, "date": date(2023, 10, 25), "away": "BBB", "home": "AAA", "period": 4, "sec_pbp": 60.0, "oi": 1, "won_pbp": True,
            "challenger_pbp": "AAA", "challenger_path": "timeout", "ctype_pbp": "foul", "n_foul_after": 0, "foul_after_desc": None}
    return pl.DataFrame([base | r for r in rows], schema_overrides={"foul_after_desc": pl.String})


def source(rows: list[dict]) -> pl.DataFrame:
    base = {"date": date(2023, 10, 25), "away": "BBB", "home": "AAA", "period": 4, "clock": "1:00", "challenger": "AAA", "initial_call": "Foul", "won": True,
            "ruling_desc": None, "game_id_src": None, "ctype": "foul", "sec": 60.0, "game_id": G, "oi": 1, "dsec": 0.0}
    return pl.DataFrame([base | r for r in rows], schema_overrides={"ruling_desc": pl.String, "game_id_src": pl.String, "oi": pl.Int64, "dsec": pl.Float64}).with_row_index("row")


def test_season_steps_add_up_to_the_table() -> None:
    p = pbp([{"oi": 1, "won_pbp": False}, {"oi": 2, "sec_pbp": 20.0}, {"oi": 3, "period": 2, "sec_pbp": 300.0}])
    s = source([{}, {"sec": 30.0, "oi": None, "dsec": None}, {"period": 2, "sec": 300.0, "oi": 3}])
    t, n = a.season_steps("2023-24", "official", 5, s, p)
    assert t.height == 3 == n["challenges"] and n["rows read"] == 5 and n["not regular season (id in the file's link, or date)"] == 2
    assert (n["matched within 5 s"], n["matched within 30 s"], n["added from the play-by-play"], n["outcome differs from the play-by-play"]) == (2, 1, 0, 1)


def test_decisions_show_the_value_replaced() -> None:
    before = pl.DataFrame({"game_id": [G] * 3, "period": [1, 2, 4], "sec": [10.0, 20.0, 30.0], "challenger": ["AAA", None, "BBB"], "won": [True, False, True],
                           "challenger_path": ["timeout", "none", "cc_timeout"], "challenger_pbp": ["AAA", None, "AAA"]})
    adj = pl.DataFrame({"game_id": [G] * 5, "period": [1, 1, 2, 4, 4], "sec": [10.0, 10.0, 20.0, 30.0, 30.0], "field": ["won", "period", "challenger", "challenger", "drop"],
                        "value": ["false", "3", "AAA", "", "true"], "reason": ["r"] * 5})
    assert a.decisions(before, adj).select("old", "new").rows() == [
        ("true", "false"), ("1", "3"), ("unknown", "AAA"), ("BBB (AAA by the timeout row)", "unknown"), ("row kept", "row removed")]


def test_call_steps_remove_one_rule_at_a_time_and_end_at_the_challengeable_calls() -> None:
    base = {"game_id": G, "season": "2023-24", "period": 4, "clock_sec": 60.0, "rating": "CC", "call_type": "Foul: Personal", "cp": "A Bee", "cp_team": "AAA", "comment": ""}
    rows = pl.DataFrame([base | r for r in (
        {}, {"rating": "IC"}, {"rating": "CNC"}, {"rating": None}, {"call_type": "Violation: Lane"}, {"call_type": None}, {"call_type": "Foul: Technical"},
        {"call_type": "Foul: Personal Take"}, {"comment": "a take foul"}, {"call_type": "Turnover: Out of Bounds", "season": "2019-20"},
        {"call_type": "Turnover: Out of Bounds"}, {"cp_team": None})], infer_schema_length=None)
    assert [n for _, n in a.call_steps(rows)] == [12, -2, -2, -1, -2, -1, -1, 3]


def trials(rows: list[dict]) -> pl.DataFrame:
    base = {"tid": 0, "game_id": G, "period": 4, "clock_sec": 60.0, "team": "AAA", "call_type": "Foul: Personal", "coach_id": 1, "season": "2023-24", "ch_left": True, "to_left": 1,
            "kind": "foul", "kind_l2m": None, "signal": False, "challenged": False, "n_prior": 0, "won_prior": 0, "prev_won": True}
    return pl.DataFrame([base | r | {"tid": i} for i, r in enumerate(rows)], schema_overrides={"kind_l2m": pl.String}, infer_schema_length=None)


def test_sample_steps_end_at_the_main_sample() -> None:
    tr = trials([{}, {"season": "2026-27"}, {"coach_id": None}, {"ch_left": False}, {"kind": "other"}, {"to_left": 0}, {"kind": "other", "kind_l2m": "foul", "challenged": True, "signal": True},
                 {"challenged": True, "n_prior": 2, "won_prior": 1}, {"signal": True, "prev_won": None}])
    n = {k.strip(): v for k, v in a.sample_steps(tr)}
    assert n["opportunities, challenge held"] == 5 and n["opportunities, challenge and timeout held (main sample)"] == 4
    assert (n["incorrect, challenged"], n["incorrect, not challenged"], n["correct, challenged"], n["correct, not challenged"]) == (1, 1, 1, 1)
    assert n["challenged and kept although the count of challenges leaves none"] == 1 and n["call type taken from the L2M report"] == 1 and n["with a previous outcome"] == 3


def test_unreversible_status_says_where_each_listed_call_would_be() -> None:
    without = trials([{}, {"clock_sec": 30.0, "ch_left": False}])
    listed = pl.DataFrame({"game_id": G, "period": 4, "clock_sec": [60.0, 30.0, 5.0], "team": "AAA", "call_type": "Foul: Personal", "class": "A", "reason": "r"})
    assert a.unreversible_status(listed, without)["without the decision"].to_list() == ["main sample", "outside the main sample", "removed by another rule"]


def test_without_unreversible_empties_the_list_and_restores_it() -> None:
    from nbachallenge import opportunities as op
    n = op.unreversible().height
    with pytest.raises(RuntimeError), a.without_unreversible():
        assert op.unreversible().height == 0
        raise RuntimeError
    assert op.unreversible().height == n > 0


def test_fill_counts_give_the_team_games_of_each_span() -> None:
    fill = pl.DataFrame({"season": "2023-24", "team": ["AAA", "BBB"], "from_date": [date(2023, 11, 1)] * 2, "to_date": [date(2023, 11, 30)] * 2, "coach_id": [1, 2]})
    tg = pl.DataFrame({"season": "2023-24", "team": "AAA", "date": [date(2023, 11, 2), date(2023, 11, 4), date(2023, 12, 4)], "coach_id": [1, 1, 1], "coach_path": ["pst", "pst", "single"]})
    assert a.fill_counts(tg, fill)["team-games"].to_list() == [2, 0]
