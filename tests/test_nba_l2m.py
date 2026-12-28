"""Tests for nbalabels.l2m: parsing NBA Last Two Minute report JSON (synthetic rows)."""

import json

import pytest

from nbalabels.l2m import L2mError, clock_seconds, load_batches, player_team, plays


def game(gid: str = "0022500100", rows: list[dict] | None = None) -> dict:
    return {
        "game": [{"GameId": gid, "GameDate": "2025-11-02T19:00:00", "Home_team_abbr": "IND", "Away_team_abbr": "CHA",
                  "HomeTeamId": 1610612754, "AwayTeamId": 1610612766}],
        "stats": [],
        "l2m": rows if rows is not None else [],
    }


def row(**kw) -> dict:
    base = {"PeriodName": "Q4", "PCTime": "01:52.6", "ImposibleIndicator": 0, "Comment": "", "CallRatingName": "CC",
            "CallType": "Foul: Personal", "CP": "Tyrese Haliburton", "DP": "Brandon Miller", "Difficulty": "Observable",
            "VideolLink": "1", "Qualifier": None, "posID": 7, "posStart": "", "posEnd": "", "posTeamId": 1610612766,
            "teamIdInFavor": None, "errorInFavor": "", "imgChart": 0}
    base.update(kw)
    return base


def test_clock_seconds():
    assert clock_seconds("01:52.6") == pytest.approx(112.6)
    assert clock_seconds("00:09") == 9.0
    assert clock_seconds("") is None


def test_player_team_reads_the_abbreviation_after_the_surname():
    c = "After the release of Green's (CHA) shot, Mathurin (IND) places a hand on him."
    assert player_team("Bennedict Mathurin", c, {"IND", "CHA"}) == "IND"
    assert player_team("Josh Green", c, {"IND", "CHA"}) == "CHA"
    assert player_team("Jaren Jackson Jr.", "Jackson Jr.'s (MEM) drive", {"MEM", "LAL"}) == "MEM"
    assert player_team("Aaron Nesmith", "Brunson (NYK) is the last to touch it.", {"IND", "NYK"}) is None
    assert player_team("", "x", {"IND"}) is None
    # an abbreviation that is neither team is not taken
    assert player_team("Josh Green", "Green (XYZ) moves", {"IND", "CHA"}) is None


def test_plays_flattens_and_cleans():
    g = game(rows=[
        row(Comment="Replay review of the foul called on Haliburton (IND) pursuant to a coach&apos;s challenge was deemed unsuccessful. "
                    "Haliburton (IND) makes contact with Miller&apos;s (CHA) arm."),
        row(PeriodName="Q5", PCTime="00:18.9", CallRatingName="IC", CallType="Stoppage: Out-of-Bounds", CP="Brandon Miller",
            Comment="Replay review of the out of bounds called on Miller (CHA) pursuant to a coach?s challenge was deemed successful.",
            Difficulty="", posID=None),
        row(CallRatingName="", Comment="  no rating  "),
    ])
    g["l2m"][1].pop("posID")
    g["l2m"][1]["posId"] = 9
    out = plays(g)
    assert len(out) == 3
    a, b, c = out
    assert a["game_id"] == "0022500100" and a["game_date"] == "2025-11-02" and a["home"] == "IND" and a["away"] == "CHA"
    assert a["period"] == 4 and a["clock_sec"] == pytest.approx(112.6)
    assert a["comment"].startswith("Replay review") and "&apos;" not in a["comment"]
    assert a["challenge"] is True and a["challenge_result"] == "unsuccessful"
    assert a["cp_team"] == "IND" and a["dp_team"] == "CHA"
    assert a["pos_id"] == 7
    assert b["period"] == 5 and b["rating"] == "IC" and b["challenge"] is True and b["challenge_result"] == "successful"
    assert b["difficulty"] is None and b["pos_id"] == 9 and b["cp_team"] == "CHA"
    assert c["rating"] is None and c["comment"] == "no rating" and c["challenge"] is False and c["challenge_result"] is None


def test_plays_rejects_a_body_without_game():
    with pytest.raises(L2mError):
        plays({"l2m": []})
    with pytest.raises(L2mError):
        plays(game(rows=[row(PeriodName="H2")]))


def test_load_batches_dedupes_and_counts_missing(tmp_path):
    def batch(name, games):
        p = tmp_path / name
        p.write_text(json.dumps({"seasons": [], "from": 0, "games": games}))
        return p

    g1 = {"game_id": "0022500100", "status": 200, "body": json.dumps(game("0022500100", [row()]))}
    g2 = {"game_id": "0022500101", "status": 200, "body": json.dumps(game("0022500101", [row(), row()]))}
    g404 = {"game_id": "0022500102", "status": 404, "body": None}
    p1 = batch("a.json", [g1, g404])
    p2 = batch("b.json", [g2, g1])
    rows, info = load_batches([p1, p2])
    assert info == {"games": 2, "missing": ["0022500102"], "duplicates": 1}
    assert [r["game_id"] for r in rows] == ["0022500100", "0022500101", "0022500101"]


def test_load_batches_refuses_a_body_for_another_game(tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps({"games": [{"game_id": "0022500999", "status": 200, "body": json.dumps(game("0022500100"))}]}))
    with pytest.raises(L2mError):
        load_batches([p])
