"""Tests for nbachallenge.l2m: the two L2M sources, one per game, committing teams and challengeable calls."""

import polars as pl
import pytest

from nbachallenge import data as d
from nbachallenge import l2m


def console(rows: list[dict]) -> pl.DataFrame:
    base = {"game_id": "0022400001", "period": 4, "clock_sec": 60.0, "rating": "CC", "call_type": "Foul: Personal", "cp": "A Bee",
            "cp_team": "AAA", "difficulty": "Observable", "comment": "", "challenge": False, "challenge_result": None}
    return l2m.console_frame([base | r for r in rows])


def test_fill_teams_from_unique_surnames_in_the_game() -> None:
    d = console([{"cp": "LeBron James", "cp_team": None}, {"cp": "Gary Trent Jr.", "cp_team": None},
                 {"cp": "Jalen Williams", "cp_team": None}, {"cp": "Bo Bee", "cp_team": "BBB"}])
    p = pl.LazyFrame({"game_id": ["0022400001"] * 6 + ["0022400009"], "player_name": ["James", "James", "Trent Jr.", "Williams", "Williams", None, "Bee"],
                      "team_tricode": ["LAL", "LAL", "TOR", "OKC", "LAL", "LAL", "CCC"]})
    roster = l2m.roster(p, ["0022400001"])
    assert roster.height == 2  # Williams plays for both teams: left out
    out = l2m.fill_teams(d, roster)
    assert out["cp_team"].to_list() == ["LAL", "TOR", None, "BBB"]


def test_fill_teams_reads_a_team_named_instead_of_a_player() -> None:
    d = console([{"cp": "Grizzlies", "cp_team": None}, {"cp": "Trail Blazers", "cp_team": None}, {"cp": "Kings", "cp_team": None}, {"cp": None, "cp_team": None}])
    p = pl.LazyFrame({"game_id": ["0022400001"] * 2, "player_name": ["Morant", "Lillard"], "team_tricode": ["MEM", "POR"]})
    names = {"Grizzlies": "MEM", "Trail Blazers": "POR", "Kings": "SAC"}
    out = l2m.fill_teams(d, l2m.roster(p, ["0022400001"]), names)
    assert out["cp_team"].to_list() == ["MEM", "POR", None, None]  # the Kings do not play in this game


def test_fill_teams_matches_names_written_without_accents_or_with_a_lost_letter() -> None:
    d = console([{"cp": "Luka Doncic", "cp_team": None}, {"cp": "Dennis Schr?der", "cp_team": None}, {"cp": "Nikola Joki\u0107", "cp_team": None}])
    p = pl.LazyFrame({"game_id": ["0022400001"] * 3, "player_name": ["Don\u010di\u0107", "Schr\u00f6der", "Jokic"], "team_tricode": ["DAL", "BKN", "DEN"]})
    assert l2m.fill_teams(d, l2m.roster(p, ["0022400001"]))["cp_team"].to_list() == ["DAL", "BKN", "DEN"]


def test_an_out_of_bounds_call_goes_to_the_team_it_went_against() -> None:
    """Off a player of BBB but wrongly given to BBB: the call went against AAA."""
    x = console([{"call_type": "Stoppage: Out-of-Bounds", "cp_team": "BBB", "rating": "IC"}, {"clock_sec": 30.0}])
    hand = pl.DataFrame({"game_id": ["0022400001"], "period": [4], "clock_sec": [60.0], "listed": ["BBB"], "team": ["AAA"]})
    assert l2m.correct_oob_teams(x, hand)["cp_team"].to_list() == ["AAA", "AAA"]
    assert l2m.correct_oob_teams(x, hand.with_columns(pl.lit(None, pl.String).alias("team")))["cp_team"].to_list() == [None, "AAA"]
    with pytest.raises(d.DataError):
        l2m.correct_oob_teams(x, hand.with_columns(pl.lit("AAA").alias("listed")))
    assert l2m.oob_teams().height == 34


def test_fill_teams_prefers_the_play_by_play_over_a_comment_typo() -> None:
    """Official comments sometimes write the wrong team after a name (Holmes (OKC) for a Sacramento player, 2019-12-11)."""
    d = console([{"cp": "Richaun Holmes", "cp_team": "OKC"}, {"cp": "Jalen Williams", "cp_team": "OKC"}])
    p = pl.LazyFrame({"game_id": ["0022400001"] * 3, "player_name": ["Holmes", "Williams", "Williams"], "team_tricode": ["SAC", "OKC", "SAC"]})
    out = l2m.fill_teams(d, l2m.roster(p, ["0022400001"]))
    assert out["cp_team"].to_list() == ["SAC", "OKC"]  # Williams is on both teams: the comment stays


def test_challengeable_calls_and_gates() -> None:
    d = pl.concat([console([{"call_type": "Foul: Personal"}, {"call_type": "Foul: Technical"}, {"call_type": "Foul: Non-Unsportsmanlike Tech Flopping"}, {"call_type": "Foul: Defense 3 Second"},
                            {"call_type": "Foul: Shooting", "rating": "INC"}, {"call_type": "Turnover: Out of Bounds"},
                            {"call_type": "Foul: Loose Ball", "cp_team": None}]),
                   console([{"game_id": "0022000001", "call_type": "Turnover: Out of Bounds"}])])
    out, dropped = l2m.challengeable(d)
    assert out.select("game_id", "call_type", "kind", "team").rows() == [
        ("0022400001", "Foul: Personal", "foul", "AAA"), ("0022400001", "Turnover: Out of Bounds", "oob", "AAA")]
    assert dropped == 1


def test_console_frame_normalizes_call_types() -> None:
    """Official reports of 2019-20 write some call types with two spaces and missing ones as N/A."""
    c = console([{"call_type": "Turnover:  Out of Bounds - Bad Pass Turn"}, {"call_type": "N/A"}, {"call_type": " Foul: Personal "}, {"call_type": None}])
    assert c["call_type"].to_list() == ["Turnover: Out of Bounds - Bad Pass Turn", None, "Foul: Personal", None]


PDF = """Spurs @ Suns (Dec 14, 2019)
(CC = Correct Call, IC = Incorrect Call, CNC = Correct Non-Call, INC = Incorrect Non-Call)
Period Time Call Type Committing Player Disadvantaged Player Review Decision
Q4 02:00.0 Foul: Personal Dejounte Murray Ricky Rubio CC
Comment: Murray (SAS) makes contact with Rubio (PHX) that affects his FOM as he sets the screen.
Q5 01:26.0 Foul: Personal Kelly Oubre Jr. Patty Mills CNC
Comment: Oubre (PHX) cleanly dislodges the basketball on Mills' (SAS) drive to the basket.
02:08.1 0 1:49.0
02:08.1 To 01:49.0
Q4 01:30.0 Foul: Loose Ball Bam Adebayo Hassan Whiteside IC Video
Comment: Adebayo (MIA) cleanly dislodges the basketball, any additional contact to Whiteside's (POR) arm is deemed
incidental.
Q4 01:38.0 Foul: Offensive Patty Mills Kelly Oubre Jr. CNC
Comment: Mills (SAS) sets the screen on Oubre Jr. (PHX) and gives him room to avoid the contact.
Q5 00:08.6 Instant Replay: Support Ruling CC
Comment: After communicating with the Replay Center, the ruling on the court of Spurs' basketball was confirmed.
Common Play Abbreviations: SQBR - Speed, Quickness, Balance, Rhythm; POC - Point of Contact; OOB - Out of Bounds; FOM - Freedom of Movement
1
12/15/2019 12:07:56PM
"""


def test_pdf_rows_read_plays_players_teams_and_wrapped_comments() -> None:
    types = ["Foul: Personal", "Foul: Loose Ball", "Foul: Offensive", "Instant Replay: Support Ruling", "Foul: Personal Take"]
    r = l2m.pdf_rows(PDF, "0021900380", types)
    assert [(x["period"], x["clock_sec"], x["call_type"], x["cp"], x["cp_team"], x["rating"]) for x in r] == [
        (4, 120.0, "Foul: Personal", "Dejounte Murray", "SAS", "CC"),
        (5, 86.0, "Foul: Personal", "Kelly Oubre Jr.", "PHX", "CNC"),
        (4, 90.0, "Foul: Loose Ball", "Bam Adebayo", "MIA", "IC"),
        (4, 98.0, "Foul: Offensive", "Patty Mills", "SAS", "CNC"),
        (5, 8.6, "Instant Replay: Support Ruling", None, None, "CC")]
    assert r[2]["comment"].endswith("is deemed incidental.") and r[0]["game_id"] == "0021900380"
    assert not any(x["challenge"] for x in r) and r[0]["difficulty"] is None


def test_challengeable_drops_take_fouls() -> None:
    """A take foul is committed on purpose to stop the clock; no coach challenges one, so it is not an opportunity.
    The report marks it by type or in the comment."""
    d = console([{"call_type": "Foul: Personal Take"},
                 {"call_type": "Foul: Personal", "comment": "Brown (BOS) commits a take foul on Ball (CHI)."},
                 {"call_type": "Foul: Personal", "comment": "Brown (BOS) makes contact with Ball (CHI)."},
                 {"call_type": "Foul: Personal", "comment": "Brown (BOS) commits a Take Foul on Ball (CHI)."}])
    out, _ = l2m.challengeable(d)
    assert out["comment"].to_list() == ["Brown (BOS) makes contact with Ball (CHI)."]
