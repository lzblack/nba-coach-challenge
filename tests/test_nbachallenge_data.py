"""Tests for nbachallenge.data: verified readers, the games table
(synthetic files with the real headers)."""

import hashlib
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from nbachallenge import data as d

T_HEAD = ("SEASON_ID,TEAM_ID,TEAM_ABBREVIATION,TEAM_NAME,GAME_ID,GAME_DATE,MATCHUP,WL,MIN,FGM,FGA,FG_PCT,FG3M,FG3A,FG3_PCT,"
          "FTM,FTA,FT_PCT,OREB,DREB,REB,AST,STL,BLK,TOV,PF,PTS,PLUS_MINUS,VIDEO_AVAILABLE")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def t_row(tid: int, abbr: str, gid: str, day: str, matchup: str) -> str:
    return f"22019,{tid},{abbr},X,{gid},{day},{matchup},W,240,,,,,,,,,,,,,,,,,,100,0,1"


def pbp_frame(rows: list[dict]) -> pl.DataFrame:
    base = {"game_id": "", "order_index": 0, "clock": "PT12M00.00S", "period": 1, "team_id": None, "team_tricode": "",
            "person_id": None, "player_name": None, "location": "", "description": "", "action_type": "", "sub_type": "",
            "is_foul": False, "score_home": "0", "score_away": "0"}
    return pl.DataFrame([base | r for r in rows], schema_overrides={"team_id": pl.Int64, "person_id": pl.Int64})


# pins


def test_pinned_manifest_is_complete() -> None:
    pins = d.load_pins()
    assert len(pins["hoopr"]) == 8 + 9 + 8  # play-by-play 2020-2027, coaches 2019-2027, officials 2020-2027
    assert len(pins["brc"]) == 7 and len(pins["official"]) == 6 and len(pins["l2m_console"]) == 4 + 9 + 2  # 2024-25 on; 2019-20 to 2023-24; two PDFs
    assert set(d.OFFICIAL.values()) == set(pins["official"])
    assert {f"T_{s}_Regular.csv" for s in d.SEASONS[:-1]} <= set(pins["gamelogs"])
    assert all(len(v) == 64 for g in pins.values() for v in g.values())


# readers

def test_reader_refuses_a_changed_file(tmp_path: Path) -> None:
    (tmp_path / "brc").mkdir()
    f = tmp_path / "brc" / "challenge.csv"
    f.write_text("Date\n1-Jan\n")
    inp = d.Inputs(tmp_path, tmp_path, {"brc": {"challenge.csv": "0" * 64}})
    with pytest.raises(d.DataError, match="sha256"):
        d.compilation_text(inp, "2019-20")
    inp = d.Inputs(tmp_path, tmp_path, {"brc": {"challenge.csv": sha(f)}})
    assert d.compilation_text(inp, "2019-20").startswith("Date")


def test_season_constants() -> None:
    assert d.SEASONS[0] == "2019-20" and d.SEASONS[-1] == "2026-27" and d.MAIN_SEASONS[-1] == "2025-26"
    assert d.END_YEAR["2019-20"] == 2020 and d.season_of_gid(pl.lit("0022300001")).meta.output_name() == "season"
    assert pl.select(d.season_of_gid(pl.lit("0022300001"))).item() == "2023-24"


def test_clock_seconds() -> None:
    assert pl.select(d.pbp_seconds(pl.lit("PT01M05.40S"))).item() == 65.4
    assert pl.select(d.pbp_seconds(pl.lit("PT00M00.00S"))).item() == 0.0


# games

def test_games_take_home_from_the_logs_and_neutral_sites_from_the_play_by_play(tmp_path: Path) -> None:
    logs = tmp_path / "gamelogs"
    logs.mkdir()
    rows = [t_row(1, "AAA", "0021900001", "2019-10-25", "AAA vs. BBB"), t_row(2, "BBB", "0021900001", "2019-10-25", "BBB @ AAA"),
            # neutral site: both teams listed as visitors
            t_row(1, "AAA", "0021900002", "2019-11-02", "AAA @ BBB"), t_row(2, "BBB", "0021900002", "2019-11-02", "BBB @ AAA")]
    (logs / "T_2019-20_Regular.csv").write_text("\n".join([T_HEAD, *rows]) + "\n")
    pbp = pbp_frame([{"game_id": "0021900001", "location": "h", "team_tricode": "AAA", "team_id": 1},
                     {"game_id": "0021900001", "location": "v", "team_tricode": "BBB", "team_id": 2},
                     {"game_id": "0021900002", "location": "h", "team_tricode": "BBB", "team_id": 2},
                     {"game_id": "0021900002", "location": "v", "team_tricode": "AAA", "team_id": 1}])
    inp = d.Inputs(tmp_path, logs, {"gamelogs": {"T_2019-20_Regular.csv": sha(logs / "T_2019-20_Regular.csv")}})
    g = d.games(inp, "2019-20", pbp.lazy()).sort("game_id")
    assert g.select("game_id", "date", "home", "away", "home_id", "away_id", "neutral").rows() == [
        ("0021900001", date(2019, 10, 25), "AAA", "BBB", 1, 2, False),
        ("0021900002", date(2019, 11, 2), "BBB", "AAA", 2, 1, True)]


def test_games_without_logs_come_from_the_play_by_play_undated(tmp_path: Path) -> None:
    pbp = pbp_frame([{"game_id": "0022600001", "location": "h", "team_tricode": "AAA", "team_id": 1},
                     {"game_id": "0022600001", "location": "h", "team_tricode": "AAA", "team_id": 1},
                     {"game_id": "0022600001", "location": "v", "team_tricode": "BBB", "team_id": 2},
                     {"game_id": "0022600001", "location": "v", "team_tricode": "", "team_id": None}])
    inp = d.Inputs(tmp_path, tmp_path, {"gamelogs": {}})
    g = d.games(inp, "2026-27", pbp.lazy())
    assert g.select("game_id", "date", "home", "away", "neutral").rows() == [("0022600001", None, "AAA", "BBB", False)]


def test_games_refuse_a_game_whose_teams_disagree(tmp_path: Path) -> None:
    logs = tmp_path / "gamelogs"
    logs.mkdir()
    rows = [t_row(1, "AAA", "0021900001", "2019-10-25", "AAA vs. BBB"), t_row(2, "BBB", "0021900001", "2019-10-25", "BBB @ AAA")]
    (logs / "T_2019-20_Regular.csv").write_text("\n".join([T_HEAD, *rows]) + "\n")
    pbp = pbp_frame([{"game_id": "0021900001", "location": "h", "team_tricode": "BBB", "team_id": 2},
                     {"game_id": "0021900001", "location": "v", "team_tricode": "AAA", "team_id": 1}])
    inp = d.Inputs(tmp_path, logs, {"gamelogs": {"T_2019-20_Regular.csv": sha(logs / "T_2019-20_Regular.csv")}})
    with pytest.raises(d.DataError, match="home team"):
        d.games(inp, "2019-20", pbp.lazy())


def test_team_nicknames_come_from_the_full_names() -> None:
    assert d.nicknames({"Memphis Grizzlies": "MEM", "Portland Trail Blazers": "POR", "LA Clippers": "LAC"}) == {
        "Memphis Grizzlies": "MEM", "Grizzlies": "MEM", "Portland Trail Blazers": "POR", "Trail Blazers": "POR", "Blazers": "POR", "LA Clippers": "LAC", "Clippers": "LAC"}
