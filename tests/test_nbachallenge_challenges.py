"""Tests for nbachallenge.challenges: source parsing, play-by-play challenge rows, matching, the season table and
head coaches (synthetic rows shaped like the real files)."""

from datetime import date

import polars as pl
import pytest

from nbachallenge import challenges as c
from nbachallenge import data as d


def pbp_rows(rows: list[dict]) -> pl.LazyFrame:
    base = {"game_id": "0021900001", "order_index": 0, "period": 4, "sec": 60.0, "team_id": None, "team_tricode": "",
            "location": "", "action_type": "", "sub_type": "", "is_foul": False, "description": "", "person_id": None,
            "player_name": None}
    return pl.DataFrame([base | r for r in rows], schema_overrides={"team_id": pl.Int64, "person_id": pl.Int64}).lazy()


TEAMS = pl.DataFrame({"game_id": ["0021900001"], "home": ["AAA"], "home_id": [1], "away": ["BBB"], "away_id": [2]})
GAMES = TEAMS.with_columns(pl.lit(date(2019, 10, 25)).alias("date"), pl.lit(False).alias("neutral"))
REPLAY = {"action_type": "Instant Replay"}


# expressions

@pytest.mark.parametrize(("raw", "sec"), [("1:05.4", 65.4), (":38", 38.0), ("00:01:05", 65.0), ("11:52", 712.0), (" 0:00.9 ", 0.9)])
def test_clock_sec(raw: str, sec: float) -> None:
    assert pl.select(c.clock_sec(pl.lit(raw))).item() == sec


@pytest.mark.parametrize(("raw", "kind"), [("Foul", "foul"), ("Loose Ball Foul", "foul"), ("GT", "gt_bi"), ("Basket Interference", "gt_bi"),
                                           ("OB", "oob"), ("Out of Bounds", "oob"), ("Home Team Possession", "oob"), ("Shot Clock", "other")])
def test_call_type(raw: str, kind: str) -> None:
    assert pl.select(c.call_type(pl.lit(raw))).item() == kind


def test_team_codes_are_normalised() -> None:
    assert pl.select(c.team(pl.Series(["PHO", " gs ", "BRK", "LAL"]))).to_series().to_list() == ["PHX", "GSW", "BKN", "LAL"]


# sources

def test_parse_official_2019_20() -> None:
    lines = ["Date Visiting Home Period Time ...", "25-Oct CHA CHI 4th 0:45.0 CHA Foul Successful link",
             "3-Jan PHO SA OT 0:12 SAS OB Unsuccessful link", "4-Jan NY BOS 2OT 1:12 BOS GT Successful link"]
    df, info = c.parse_official(lines, "2019-20")
    assert info == {"rows": 3, "dated_lines": 3, "garbled": 0}
    assert df.select("date", "away", "home", "period", "sec", "challenger", "ctype", "won").rows() == [
        (date(2019, 10, 25), "CHA", "CHI", 4, 45.0, "CHA", "foul", True),
        (date(2020, 1, 3), "PHX", "SAS", 5, 12.0, "SAS", "oob", False),
        (date(2020, 1, 4), "NYK", "BOS", 6, 72.0, "BOS", "gt_bi", True)]


def test_parse_official_2020_21_reads_interleaved_team_text() -> None:
    lines = ["12/22/2020 GSW BKN Called Foul BKN Challenge Won 1 5:56 video",
             "12/23/2020 NYK IND Home Team PosseNssYioKn Challenge Lost 4 1:02 video",
             "12/24/2020 NYK IND Home Team PosseXXssion Challenge Lost 4 1:02 video"]  # two leftover letters: not a team, skipped
    df, info = c.parse_official(lines, "2020-21")
    assert info == {"rows": 2, "dated_lines": 3, "garbled": 1}
    assert df.select("challenger", "initial_call", "ctype", "won", "period").rows() == [
        ("BKN", "Called Foul", "foul", True, 1), ("NYK", "Home Team Possession", "oob", False, 4)]


def test_parse_official_2026_27_takes_the_game_id_from_the_link() -> None:
    lines = ["10/21/2026 HOU OKC Challenge of Called Foul Foul: Shooting Overturned Foul overturned OKC Successful 4 1:12.3 "
             "https://videos.nba.com/x/0022600005_1",
             "10/22/2026 LAL GSW Challenge OOB Out of Bounds Stands Away team ball LAL Unsuccessful 2 0:30 https://x/none"]
    df, _ = c.parse_official(lines, "2026-27")
    assert df.select("game_id_src", "ctype", "won", "ruling_desc", "sec").rows() == [
        ("0022600005", "foul", True, "Foul overturned", 72.3), (None, "oob", False, "Away team ball", 30.0)]


def test_parse_official_reads_rows_whose_final_ruling_cell_is_blank() -> None:
    lines = ["11/03/2023 MEM POR Challenge of Called Foul Offensive Foul Inadvertent Whistle - Away Team Retains Possession MEM Successful 4 05:41.0 https://x/",
             "01/29/2024 ORL DAL Challenge of Called Foul Defensive Foul Defensive Foul DAL Successful 4 09:38.0 https://x/ON-AIR/0022300666_2024"]
    df, info = c.parse_official(lines, "2023-24")
    assert info["rows"] == info["dated_lines"] == 2
    assert df.select("challenger", "initial_call", "ruling_desc", "ctype", "won", "sec", "game_id_src").rows() == [
        ("MEM", "Challenge of Called Foul | Offensive Foul", "Inadvertent Whistle - Away Team Retains Possession", "foul", True, 341.0, None),
        ("DAL", "Challenge of Called Foul | Defensive Foul", "Defensive Foul", "foul", True, 578.0, "0022300666")]


def test_regular_season_drops_rows_linked_to_other_games() -> None:
    src = src_rows([{"game_id_src": "0012500001"}, {"game_id_src": "0022500001"}, {"game_id_src": None}, {"game_id_src": "0062500001"}])
    assert c.regular_season(src, None)["game_id_src"].to_list() == ["0022500001", None]


def test_regular_season_drops_rows_without_a_game_id_dated_before_the_first_game() -> None:
    src = src_rows([{"game_id_src": None, "date": date(2024, 10, 15)}, {"game_id_src": None, "date": date(2024, 10, 22)}])
    assert c.regular_season(src, date(2024, 10, 22))["date"].to_list() == [date(2024, 10, 22)]


def test_compilation_opponents_rewrite_the_teams_of_the_named_rows_only() -> None:
    src = src_rows([{"date": date(2023, 1, 22), "away": "GSW", "home": "PHX", "period": 3, "sec": 54.4, "challenger": "PHX"},
                    {"date": date(2023, 1, 22), "away": "GSW", "home": "PHX", "period": 4, "sec": 66.0, "challenger": "GSW"},
                    {"date": date(2023, 1, 22), "away": "BKN", "home": "GSW", "period": 4, "sec": 295.0, "challenger": "BKN"}])
    out = c.fix_log_teams(src)
    assert out.select("away", "home", "challenger").rows() == [("MEM", "PHX", "PHX"), ("MEM", "PHX", "MEM"), ("BKN", "GSW", "BKN")]
    assert out.columns == src.columns


def test_a_compilation_opponents_line_that_keys_no_row_of_the_season_is_refused() -> None:
    src = src_rows([{"date": date(2023, 1, 22), "away": "GSW", "home": "PHX", "period": 4, "sec": 66.0, "challenger": "GSW"}])
    with pytest.raises(d.DataError, match="compilation_opponents"):
        c.fix_log_teams(src)
    other = src.with_columns(pl.lit(date(2024, 1, 22)).alias("date"))  # a season without lines passes unchanged
    assert c.fix_log_teams(other).equals(other)


def test_compilation_opponents_lines_have_a_reason() -> None:
    f = c.log_team_fixes()
    assert f.height == 3 and f.filter(pl.col("reason").fill_null("").str.len_chars() < 20).height == 0


def test_log_rows_of_a_cup_final_are_dropped_and_other_rows_without_a_game_refused() -> None:
    j = pl.DataFrame({"game_id": [None, "g1"], "date": [date(2025, 12, 16), date(2025, 12, 16)], "away": ["SAS", "A"], "home": ["NYK", "B"]})
    out, n = c.drop_cup_finals(j)
    assert out["game_id"].to_list() == ["g1"] and n == 1
    with pytest.raises(d.DataError, match="no regular-season game"):
        c.drop_cup_finals(j.with_columns(pl.lit(date(2025, 12, 20)).alias("date")))


def test_parse_compilation_formats() -> None:
    raw19 = "Date,Visiting,Home,Period,Time,Challenging Team,Challenge Type,Result,Link\n25-Oct,CHA,CHI,4th,0:45,CHA,Foul,Successful,x\n" \
            "1/5/20,PHO,SA,OT,0:12,SA,OB,Unsuccessful,x\n,,,,,,,,\n"
    df = c.parse_compilation(raw19, "2019-20")
    assert df.select("date", "away", "home", "period", "sec", "ctype", "won").rows() == [
        (date(2019, 10, 25), "CHA", "CHI", 4, 45.0, "foul", True), (date(2020, 1, 5), "PHX", "SAS", 5, 12.0, "oob", False)]
    raw24 = ",Date,Visiting,Home,Initial Call,Challenging Team,Outcome,Period,Time,Link\n0,11/02/2024,BOS,NYK,Called Foul,BOS,Won,4,1:02.1,x\n" \
            "1,11/03/24,BOS,NYK,Out of Bounds,NYK, Lost ,5,0:05,x\n"
    df = c.parse_compilation(raw24, "2024-25")
    assert df.select("date", "period", "sec", "challenger", "ctype", "won").rows() == [
        (date(2024, 11, 2), 4, 62.1, "BOS", "foul", True), (date(2024, 11, 3), 5, 5.0, "NYK", "oob", False)]


# play-by-play challenge rows

def test_pbp_challenger_from_a_timeout_row_before_the_review() -> None:
    p = pbp_rows([{"order_index": 1, "is_foul": True, "location": "v", "action_type": "Foul", "sub_type": "Personal"},
                  {"order_index": 2, "action_type": "Timeout", "sub_type": "Coach Challenge", "location": "h"},
                  {"order_index": 3, **REPLAY, "sub_type": "Coach Challenge Ruling Stands"}])
    ch = c.pbp_challenges(p, TEAMS)
    assert ch.select("challenger_pbp", "challenger_path", "ctype_pbp", "won_pbp", "oi").rows() == [("AAA", "cc_timeout", "foul", False, 3)]


def test_pbp_challenger_falls_back_to_the_fouling_team_then_the_turnover_team() -> None:
    p = pbp_rows([{"order_index": 1, "is_foul": True, "location": "v", "action_type": "Foul", "sub_type": "Personal"},
                  {"order_index": 2, **REPLAY, "sub_type": "Coach Challenge Support Ruling"},
                  {"order_index": 5, "sec": 30.0, "action_type": "Turnover", "location": "h", "description": "Out of Bounds Lost Ball"},
                  {"order_index": 6, "sec": 30.0, **REPLAY, "sub_type": "Coach Challenge Overturn Ruling"},
                  {"order_index": 7, "sec": 30.0, "action_type": "Timeout", "sub_type": "Coach Challenge", "location": "v"}])
    ch = c.pbp_challenges(p, TEAMS).sort("oi")
    assert ch.select("challenger_pbp", "challenger_path", "ctype_pbp", "won_pbp").rows() == [
        ("BBB", "foul_team", "foul", False), ("BBB", "cc_timeout_after", "oob", True)]


def test_pbp_successful_foul_challenge_whose_foul_row_is_reassigned_has_no_type() -> None:
    # an overturned foul is deleted from the play-by-play; the reassigned foul follows the review
    p = pbp_rows([{"order_index": 2, **REPLAY, "sub_type": "Coach Challenge Overturn Ruling"},
                  {"order_index": 3, "is_foul": True, "location": "h", "action_type": "Foul", "sub_type": "Personal", "description": "X P.FOUL"},
                  {"order_index": 4, "is_foul": True, "location": "v", "action_type": "Foul", "sub_type": "Technical"}])
    ch = c.pbp_challenges(p, TEAMS)
    assert ch.select("challenger_pbp", "challenger_path", "ctype_pbp", "won_pbp", "n_foul_after", "foul_after_desc").rows() == [
        (None, "none", "unknown", True, 1, "X P.FOUL")]


def test_coach_technicals_leave_out_players() -> None:
    p = pbp_rows([{"order_index": 1, "action_type": "Foul", "sub_type": "Technical", "person_id": 77},
                  {"order_index": 2, "action_type": "Foul", "sub_type": "Technical", "person_id": 5},
                  {"order_index": 3, "action_type": "Made Shot", "person_id": 5},
                  {"order_index": 4, "action_type": "Ejection", "person_id": 78}])
    assert sorted(c.technicals(p)["person_id"].to_list()) == [77, 78]


# matching

def src_rows(rows: list[dict]) -> pl.DataFrame:
    base = {"date": date(2019, 10, 25), "away": "BBB", "home": "AAA", "period": 4, "sec": 60.0, "challenger": "AAA",
            "ctype": "foul", "initial_call": "Foul", "won": False, "ruling_desc": None, "game_id_src": None}
    return pl.DataFrame([base | r for r in rows], schema_overrides={"ruling_desc": pl.String, "game_id_src": pl.String})


def pbp_ch(rows: list[dict]) -> pl.DataFrame:
    base = {"game_id": "0021900001", "period": 4, "oi": 1, "sec_pbp": 60.0, "date": date(2019, 10, 25), "away": "BBB", "home": "AAA",
            "won_pbp": False, "challenger_pbp": "AAA", "challenger_path": "timeout", "ctype_pbp": "foul", "n_foul_after": 0,
            "foul_after_desc": None}
    return pl.DataFrame([base | r for r in rows], schema_overrides={"foul_after_desc": pl.String, "challenger_pbp": pl.String})


def test_attach_games_by_link_then_date_then_unique_teams() -> None:
    games = pl.concat([GAMES, GAMES.with_columns(pl.lit("0021900009").alias("game_id"), pl.lit(date(2019, 12, 1)).alias("date"))])
    pbp = pbp_ch([{"oi": 1}, {"game_id": "0021900009", "oi": 2, "sec_pbp": 30.0, "date": date(2019, 12, 1)}])
    src = src_rows([{"game_id_src": "0021900007"}, {}, {"date": None, "sec": 31.0}, {"date": None, "sec": 300.0}])
    out = c.attach_games(src, games, pbp)
    assert out.select("game_id", "game_path").rows() == [("0021900007", "link"), ("0021900001", "date"), ("0021900009", "teams"), (None, "none")]


def test_match_rows_is_one_to_one_and_closest_first() -> None:
    pbp = pbp_ch([{"oi": 1, "sec_pbp": 60.0}, {"oi": 2, "sec_pbp": 50.0}])
    src = src_rows([{"sec": 57.0}, {"sec": 59.0}, {"sec": 40.0}]).with_columns(pl.lit("0021900001").alias("game_id"))
    out = c.match_rows(src, pbp)
    # row 1 (1 s) takes oi 1; row 0 then takes oi 2 (7 s is beyond 5 s: unmatched); row 2 is 10 s from oi 2: unmatched
    assert out["oi"].to_list() == [None, 1, None]
    src = src_rows([{"sec": 57.0}, {"sec": 59.0}, {"sec": 52.0}]).with_columns(pl.lit("0021900001").alias("game_id"))
    assert c.match_rows(src, pbp)["oi"].to_list() == [None, 1, 2]


def test_loose_passes_swap_sides_allow_a_day_and_then_match_the_unique_game_and_team() -> None:
    pbp = pbp_ch([{"oi": 1, "sec_pbp": 60.0}, {"oi": 2, "sec_pbp": 400.0, "period": 2, "challenger_pbp": "BBB"}])
    j = src_rows([{"away": "AAA", "home": "BBB", "date": date(2019, 10, 26), "sec": 80.0},  # sides swapped, a day off, 20 s
                  {"period": 1, "sec": 10.0, "challenger": "BBB"}])  # wrong period: same game and team, unique
    j = j.with_row_index("row").with_columns(pl.lit("0021900001").alias("game_id"), pl.lit(None, pl.Int64).alias("oi"),
                                             pl.lit(None, pl.Float64).alias("dsec"))
    out, info = c.loose_pass(j, pbp)
    assert out.select("oi", "match_pass").rows() == [(1, "loose"), (2, "same_game_team")]
    assert out.select("period", "sec").rows() == pbp.select("period", "sec_pbp").rows()  # the review's quarter and clock
    assert info == {"unmatched": 2, "loose": 1, "same_game_team": 1}


# season table

def test_season_table_prefers_the_log_and_adds_unmatched_play_by_play_rows() -> None:
    pbp = pbp_ch([{"oi": 1, "won_pbp": True, "challenger_pbp": "AAA"}, {"oi": 2, "sec_pbp": 20.0, "won_pbp": True, "ctype_pbp": "unknown"}])
    j = src_rows([{"won": True}]).with_row_index("row").with_columns(pl.lit("0021900001").alias("game_id"), pl.lit(1, pl.Int64).alias("oi"),
                                                                       pl.lit(0.0).alias("dsec"), pl.lit("strict").alias("match_pass"))
    t = c.season_table("2021-22", "compilation", j, pbp)
    assert t.select("source", "oi", "won", "challenger", "ctype", "type_from_log", "outcome_agrees_pbp").rows() == [
        ("compilation", 1, True, "AAA", "foul", True, True), ("pbp", 2, True, "AAA", "unknown", False, None)]


# head coaches

def cand(rows: list[tuple[int, int, str, int]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={"team_id": pl.Int64, "coach_id": pl.Int64, "coach_name": pl.String, "file": pl.Int64}, orient="row")


def tg(season: str, n: int, tid: int = 1) -> pl.DataFrame:
    return pl.DataFrame({"season": season, "team_id": tid, "game_id": [f"g{i}" for i in range(n)], "seq": list(range(n))})


def sight(season: str, rows: list[tuple[int, int, str]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={"coach_id": pl.Int64, "team_id": pl.Int64, "game_id": pl.String}, orient="row").with_columns(
        pl.lit(season).alias("season"))


def test_single_coach_covers_the_season() -> None:
    out = c.assign_coaches(tg("2021-22", 3), cand([(1, 10, "A", 2021), (1, 10, "A", 2022)]), sight("2021-22", []))
    assert out["coach_id"].to_list() == [10, 10, 10] and out["coach_path"].unique().to_list() == ["single"]


def test_midseason_change_split_by_sightings() -> None:
    k = cand([(1, 10, "A", 2021), (1, 11, "B", 2022)])
    out = c.assign_coaches(tg("2021-22", 6), k, sight("2021-22", [(10, 1, "g1"), (11, 1, "g4")]))
    # A sighted at game 1 (extended back: every file-2021 coach is sighted), B at game 4 (extended forward); 2-3 unknown
    assert out["coach_id"].to_list() == [10, 10, None, None, 11, 11] and out["coach_path"][0] == "sightings"


def test_unsighted_coach_leaves_the_open_end_missing() -> None:
    k = cand([(1, 10, "A", 2021), (1, 11, "B", 2022), (1, 12, "C", 2022)])  # C never sighted: the end stays open
    out = c.assign_coaches(tg("2021-22", 6), k, sight("2021-22", [(10, 1, "g1"), (11, 1, "g3")]))
    assert out["coach_id"].to_list() == [10, 10, None, 11, None, None] and out["coach_path"][0] == "sightings_partial"


def test_overlapping_sightings_are_a_conflict() -> None:
    k = cand([(1, 10, "A", 2021), (1, 11, "B", 2022)])
    out = c.assign_coaches(tg("2021-22", 5), k, sight("2021-22", [(10, 1, "g1"), (11, 1, "g2"), (10, 1, "g3")]))
    assert out["coach_id"].null_count() == 5 and out["coach_path"][0] == "conflict"


def test_undated_season_with_two_coaches_stays_missing() -> None:
    k = cand([(1, 10, "A", 2026), (1, 11, "B", 2027)])
    out = c.assign_coaches(tg("2026-27", 3), k, sight("2026-27", []))
    assert out["coach_id"].null_count() == 3 and out["coach_path"][0] == "missing_no_dates"


def test_sightings_drop_a_coach_listed_for_both_teams() -> None:
    techs = pl.DataFrame({"game_id": ["0021900001", "0021900001"], "person_id": [10, 20]})
    k = cand([(1, 10, "A", 2019), (2, 10, "A", 2020), (2, 20, "B", 2019)])
    s = c.sightings(techs, GAMES, k, staff([]), "2019-20")
    assert s.select("coach_id", "team_id").rows() == [(20, 2)]


def staff(rows: list[tuple[int, int, str, int]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={"team_id": pl.Int64, "coach_id": pl.Int64, "coach_type": pl.String, "file": pl.Int64}, orient="row")


def test_sightings_use_only_the_listings_of_the_season() -> None:
    # coach 10 is listed as team 2's head coach only in the 2021 file; in 2019-20 (files 2019, 2020) his technical in a
    # game against team 2 is no sighting for team 2 (Splitter: Chicago's head coach in the 2027 file, Portland's interim
    # in 2025-26)
    techs = pl.DataFrame({"game_id": ["0021900001"], "person_id": [10]})
    s = c.sightings(techs, GAMES, cand([(2, 10, "A", 2021)]), staff([]), "2019-20")
    assert s.height == 0


def test_sightings_count_an_assistant_of_the_season_who_is_a_head_coach_in_some_file() -> None:
    # an assistant of team 1 in the season's files who is listed as a head coach in any file (a promoted interim)
    # counts; an assistant never listed as head coach does not
    techs = pl.DataFrame({"game_id": ["0021900001", "0021900001"], "person_id": [10, 30]})
    k = cand([(2, 10, "A", 2021)])
    st = staff([(1, 10, "Assistant Coach", 2020), (1, 30, "Assistant Coach", 2020)])
    s = c.sightings(techs, GAMES, k, st, "2019-20")
    assert s.select("coach_id", "team_id").rows() == [(10, 1)]


def test_team_games_number_each_team_season_by_date() -> None:
    games = pl.DataFrame({"game_id": ["0021900002", "0021900001"], "date": [date(2019, 10, 27), date(2019, 10, 25)], "home": ["AAA", "BBB"],
                          "home_id": [1, 2], "away": ["BBB", "AAA"], "away_id": [2, 1], "neutral": [False, False]})
    t = c.team_games(games, "2019-20").sort("team_id", "seq")
    assert t.select("team_id", "game_id", "seq", "team").rows() == [
        (1, "0021900001", 0, "AAA"), (1, "0021900002", 1, "AAA"), (2, "0021900001", 0, "BBB"), (2, "0021900002", 1, "BBB")]


def test_sightings_carry_forward_the_last_head_coach_when_the_season_lists_none() -> None:
    # hoopR's 2025 and 2026 files list no head coach for Chicago; Donovan, listed through the 2024 file, still counts
    techs = pl.DataFrame({"game_id": ["0021900001"], "person_id": [20]})
    s = c.sightings(techs, GAMES, cand([(2, 20, "B", 2017), (2, 20, "B", 2018)]), staff([]), "2019-20")
    assert s.select("coach_id", "team_id", "listed").rows() == [(20, 2, True)]
    s = c.sightings(techs, GAMES, cand([(2, 20, "B", 2018), (2, 21, "C", 2020)]), staff([]), "2019-20")
    assert s.height == 0


def test_sightings_mark_a_promoted_assistant_as_not_listed() -> None:
    techs = pl.DataFrame({"game_id": ["0021900001"], "person_id": [10]})
    s = c.sightings(techs, GAMES, cand([(2, 10, "A", 2021)]), staff([(1, 10, "Assistant Coach", 2020)]), "2019-20")
    assert s.select("coach_id", "team_id", "listed").rows() == [(10, 1, False)]


def sight_l(season: str, rows: list[tuple[int, int, str, bool]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={"coach_id": pl.Int64, "team_id": pl.Int64, "game_id": pl.String, "listed": pl.Boolean}, orient="row").with_columns(
        pl.lit(season).alias("season"))


def test_a_promoted_assistant_inside_the_head_coach_span_is_ignored() -> None:
    # an assistant who was a head coach elsewhere draws a technical while the listed head coach is coaching
    k = cand([(1, 10, "A", 2021), (1, 10, "A", 2022)])
    out = c.assign_coaches(tg("2021-22", 6), k, sight_l("2021-22", [(10, 1, "g0", True), (30, 1, "g2", False), (10, 1, "g4", True)]))
    assert out["coach_id"].to_list() == [10] * 6 and out["coach_path"][0] == "single"


def test_a_promoted_assistant_after_the_head_coach_span_takes_over() -> None:
    k = cand([(1, 10, "A", 2021)])
    out = c.assign_coaches(tg("2021-22", 6), k, sight_l("2021-22", [(10, 1, "g1", True), (30, 1, "g4", False), (30, 1, "g5", False)]))
    assert out["coach_id"].to_list() == [10, 10, None, None, 30, 30] and out["coach_path"][0] == "sightings"


def test_a_promoted_assistant_needs_two_technicals_in_the_team_season() -> None:
    # one technical by an assistant is weak evidence that he coached (Scott Brooks at Portland in 2021-22); two or more
    # count (Splitter at Portland in 2025-26: seven)
    k = cand([(1, 10, "A", 2021)])
    one = c.assign_coaches(tg("2021-22", 6), k, sight_l("2021-22", [(30, 1, "g4", False)]))
    assert one["coach_id"].to_list() == [10] * 6
    two = c.assign_coaches(tg("2021-22", 6), k, sight_l("2021-22", [(30, 1, "g3", False), (30, 1, "g5", False)]))
    assert two["coach_id"].to_list() == [None, None, None, 30, 30, 30]


def test_a_head_coach_of_the_season_is_not_also_a_promoted_assistant_elsewhere() -> None:
    # Charles Lee: Charlotte's head coach in the 2025 file and Boston's assistant in the 2024 file; his technicals in
    # Charlotte-Boston games count for Charlotte only
    techs = pl.DataFrame({"game_id": ["0021900001"], "person_id": [10]})
    s = c.sightings(techs, GAMES, cand([(2, 10, "A", 2020)]), staff([(1, 10, "Assistant Coach", 2019)]), "2019-20")
    assert s.select("coach_id", "team_id", "listed").rows() == [(10, 2, True)]


def test_one_technical_counts_for_an_assistant_later_listed_as_the_same_team_s_head_coach() -> None:
    # Doug Christie: Sacramento's assistant in 2024-25, interim after Brown, Sacramento's head coach in the 2026 file
    techs = pl.DataFrame({"game_id": ["0021900001"], "person_id": [10]})
    s = c.sightings(techs, GAMES, cand([(1, 10, "A", 2021)]), staff([(1, 10, "Assistant Coach", 2020)]), "2019-20")
    assert s.select("coach_id", "team_id", "listed", "later_head").rows() == [(10, 1, False, True)]
    k = cand([(1, 20, "B", 2021), (1, 10, "A", 2023)])
    out = c.assign_coaches(tg("2021-22", 6), k, sight_l("2021-22", [(20, 1, "g1", True), (10, 1, "g4", False)]).with_columns(
        (pl.col("coach_id") == 10).alias("later_head")))
    assert out["coach_id"].to_list() == [20, 20, None, None, 10, 10]


def test_a_dated_span_replaces_a_coach_placed_by_an_early_technical_foul() -> None:
    """Beilein coached Cleveland until 19 February 2020; his assistant's technical fouls came before that."""
    tg = pl.DataFrame({"season": ["2019-20"] * 2, "team": ["CLE"] * 2, "date": [date(2019, 12, 1), date(2020, 3, 1)], "coach_id": [2794, 2794],
                       "coach_name": ["J.B. Bickerstaff"] * 2, "coach_path": ["sightings_partial"] * 2})
    assert c.fill_coaches(tg)["coach_name"].to_list() == ["John Beilein", "J.B. Bickerstaff"]


def test_coach_fill_assigns_dated_spans_to_missing_team_games_only() -> None:
    """Team-games without a head coach get the coach of a hand-coded span dated from PST's hiring and firing rows
    (coach_fill.csv); assigned games keep their coach, games outside every span stay missing."""
    import datetime as dt
    tg = pl.DataFrame({"season": ["2019-20"] * 4, "team": ["NYK", "NYK", "CHI", "CHI"],
                       "date": [dt.date(2019, 11, 1), dt.date(2019, 12, 20), dt.date(2020, 1, 25), dt.date(2020, 1, 26)],
                       "coach_id": [None, None, 1256, None], "coach_name": [None, None, "Jim Boylen", None],
                       "coach_path": ["missing", "missing", "sightings_partial", "sightings_partial"]},
                      schema_overrides={"coach_id": pl.Int64, "coach_name": pl.String})
    out = c.fill_coaches(tg)
    assert out["coach_id"].to_list() == [2614, None, 1256, 1256]
    assert out["coach_path"].to_list() == ["pst", "missing", "sightings_partial", "pst"]
    f = c.coach_fill()
    assert f.filter(pl.col("from_date") > pl.col("to_date")).height == 0


# challengers: the rules on challenges per team and game

def chal(rows: list[dict], season: str = "2021-22") -> pl.DataFrame:
    base = {"season": season, "game_id": "0022100001", "period": 4, "sec": 60.0, "challenger": "AAA", "challenger_src": "log",
            "challenger_pbp": "AAA", "challenger_path": "timeout", "won": False}
    return pl.DataFrame([base | r for r in rows], schema_overrides={"challenger": pl.String, "challenger_pbp": pl.String})


NO_ADJ = pl.DataFrame(schema={"game_id": pl.String, "period": pl.Int64, "sec": pl.Float64, "field": pl.String, "value": pl.String, "reason": pl.String})


def test_illegal_sequences_apply_one_challenge_then_two_after_a_success_across_overtime() -> None:
    two = [{"period": 2, "sec": 300.0, "won": True}, {"period": 5, "sec": 10.0}]
    assert c.illegal_sequences(chal(two, "2022-23")).select("game_id", "challenger", "n").rows() == [("0022100001", "AAA", 2)]
    assert c.illegal_sequences(chal(two, "2023-24")).height == 0
    lost_first = [{"period": 2, "sec": 300.0, "won": False}, {"period": 4, "sec": 10.0, "won": True}]
    assert c.illegal_sequences(chal(lost_first, "2023-24")).height == 1
    three = [{"period": 1, "sec": 300.0, "won": True}, {"period": 2, "sec": 300.0, "won": True}, {"period": 5, "sec": 10.0}]
    assert c.illegal_sequences(chal(three, "2026-27")).height == 1
    order = [{"period": 4, "sec": 10.0, "won": False}, {"period": 4, "sec": 300.0, "won": True}]  # the earlier clock is the first
    assert c.illegal_sequences(chal(order, "2023-24")).height == 0
    other_team = [{"period": 2, "sec": 300.0}, {"period": 4, "sec": 10.0, "challenger": "BBB"}, {"period": 3, "sec": 5.0, "challenger": None}]
    assert c.illegal_sequences(chal(other_team, "2021-22")).height == 0


def test_a_coach_challenge_timeout_row_names_the_challenger() -> None:
    ch = chal([{"challenger_pbp": "BBB", "challenger_path": "cc_timeout"}, {"period": 2, "challenger_pbp": "BBB", "challenger_path": "timeout",
                                                                             "game_id": "0022100002"}])
    out, info = c.resolve_challengers(ch, NO_ADJ)
    assert out.select("challenger", "challenger_src", "challenger_log").rows() == [("BBB", "pbp_cc_timeout", "AAA"), ("AAA", "log", "AAA")]
    assert info["pbp_cc_timeout"] == 1


def test_a_single_timeout_flip_that_makes_the_game_legal_is_taken() -> None:
    ch = chal([{"period": 2, "sec": 300.0, "challenger_pbp": "BBB"}, {"period": 4, "sec": 30.0}])
    out, info = c.resolve_challengers(ch, NO_ADJ)
    assert out.select("challenger", "challenger_src").rows() == [("BBB", "pbp_sequence"), ("AAA", "log")]
    assert info["pbp_sequence"] == 1 and c.illegal_sequences(out).height == 0


def test_no_flip_when_it_breaks_the_other_team_or_rests_on_the_called_foul() -> None:
    breaks = chal([{"period": 2, "sec": 300.0, "challenger_pbp": "BBB"}, {"period": 4, "sec": 30.0}, {"period": 3, "sec": 30.0, "challenger": "BBB",
                                                                                                       "challenger_pbp": "BBB"}])
    out, _ = c.resolve_challengers(breaks, NO_ADJ)
    assert out["challenger"].to_list() == ["AAA", "AAA", "BBB"]
    foul = chal([{"period": 2, "sec": 300.0, "challenger_pbp": "BBB", "challenger_path": "foul_team", "won": True}, {"period": 4, "sec": 30.0}])
    out, _ = c.resolve_challengers(foul, NO_ADJ)
    assert out["challenger"].to_list() == ["AAA", "AAA"]
    two = chal([{"period": 2, "sec": 300.0, "challenger_pbp": "BBB"}, {"period": 4, "sec": 30.0, "challenger_pbp": "BBB"}])
    out, _ = c.resolve_challengers(two, NO_ADJ)  # either flip would do: left for the adjudication file
    assert out["challenger"].to_list() == ["AAA", "AAA"]
    with pytest.raises(c.d.DataError, match="0022100001"):
        c.check_sequences(out)


def test_adjudications_set_challenger_outcome_or_period_of_exactly_one_row() -> None:
    ch = chal([{"period": 2, "sec": 300.0}, {"period": 4, "sec": 30.0}, {"period": 4, "sec": 20.0}])
    adj = pl.DataFrame({"game_id": ["0022100001"] * 4, "period": [2, 4, 4, 4], "sec": [300.0, 30.0, 30.0, 20.0],
                        "field": ["challenger", "challenger", "won", "period"], "value": ["", "BBB", "true", "3"], "reason": ["r"] * 4})
    out, info = c.resolve_challengers(ch, adj)
    assert out.select("challenger", "won", "period", "challenger_src").rows() == [
        (None, False, 2, "adjudicated"), ("BBB", True, 4, "adjudicated"), ("AAA", False, 3, "adjudicated")]
    assert info["adjudicated"] == 3
    with pytest.raises(c.d.DataError, match="matches 0 rows"):
        c.resolve_challengers(ch, adj.with_columns(pl.lit(99.0).alias("sec")).head(1))
    with pytest.raises(c.d.DataError, match="field"):
        c.resolve_challengers(ch, adj.with_columns(pl.lit("team").alias("field")).head(1))


def test_an_adjudication_can_drop_a_row_written_twice() -> None:
    ch = chal([{"period": 4, "sec": 166.4, "won": True}, {"period": 4, "sec": 166.0, "won": True, "challenger": None}])
    adj = pl.DataFrame({"game_id": ["0022100001"], "period": [4], "sec": [166.0], "field": ["drop"], "value": ["true"], "reason": ["one review written twice"]})
    out, _ = c.resolve_challengers(ch, adj)
    assert out["sec"].to_list() == [166.4]
    with pytest.raises(c.d.DataError, match="drop"):
        c.resolve_challengers(ch, adj.with_columns(pl.lit("yes").alias("value")))


def test_adjudication_file_lines_have_a_reason_and_a_known_field() -> None:
    a = c.adjudications()
    assert a.height > 0 and a.filter(pl.col("reason").fill_null("").str.len_chars() < 20).height == 0
    assert set(a["field"].to_list()) <= {"challenger", "won", "period", "drop"}


# game dates where the game logs end

def test_fill_dates_from_the_challenge_log_and_the_l2m_reports() -> None:
    games = pl.DataFrame({"game_id": ["g1", "g2", "g3"], "date": pl.Series([None, None, date(2026, 10, 20)], dtype=pl.Date)})
    known = pl.DataFrame({"game_id": ["g1", "g1", "g2", "g9"], "date": [date(2026, 10, 21), date(2026, 10, 21), date(2026, 11, 6), date(2026, 11, 1)]})
    out = c.fill_dates(games, known)
    assert out.select("game_id", "date").rows() == [("g1", date(2026, 10, 21)), ("g2", date(2026, 11, 6)), ("g3", date(2026, 10, 20))]
    with pytest.raises(c.d.DataError, match="g1"):
        c.fill_dates(games, pl.concat([known, pl.DataFrame({"game_id": ["g1"], "date": [date(2026, 10, 22)]})]))
    with pytest.raises(c.d.DataError, match="g3"):
        c.fill_dates(games, pl.DataFrame({"game_id": ["g3"], "date": [date(2026, 10, 21)]}))
