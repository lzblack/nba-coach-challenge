"""Parse NBA Last Two Minute (L2M) reports (official.nba.com/l2m/json/<gameId>.json) saved in batch files: JSON objects
with games, a list of game_id, status (HTTP) and body (the report's text).

One row per graded play. The league fills neither teamIdInFavor nor errorInFavor on incorrect calls in these files,
so the teams of the committing (CP) and disadvantaged (DP) players are read
from the comment, where a player is written as "Surname (ABC)"; None when the comment does not name the player's team.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path


class L2mError(ValueError):
    pass


_CHALLENGE = re.compile(r"coach.s challenge", re.I)
_RESULT = re.compile(r"was deemed (un)?successful", re.I)
_PERIOD = re.compile(r"Q(\d+)$")


def clock_seconds(pctime: str) -> float | None:
    """Seconds left in the period from 'MM:SS' or 'MM:SS.t'."""
    m = re.fullmatch(r"(\d+):(\d+(?:\.\d+)?)", (pctime or "").strip())
    return int(m.group(1)) * 60 + float(m.group(2)) if m else None


def player_team(name: str, comment: str, teams: set[str]) -> str | None:
    """Team abbreviation written after the player's surname in the comment, if it is one of the game's teams."""
    parts = (name or "").split()
    if not parts:
        return None
    for surname in dict.fromkeys([" ".join(parts[1:]), parts[-1]]):
        if not surname:
            continue
        for m in re.finditer(re.escape(surname) + r"(?:'s|s')?\s*\(([A-Z]{2,3})\)", comment):
            if m.group(1) in teams:
                return m.group(1)
    return None


def plays(body: dict) -> list[dict]:
    """Flatten one report into graded-play rows."""
    try:
        g = body["game"][0]
        gid, home, away = g["GameId"], g["Home_team_abbr"], g["Away_team_abbr"]
    except (KeyError, IndexError, TypeError) as e:
        raise L2mError(f"report without game header: {e!r}") from e
    teams = {home, away}
    out = []
    for p in body.get("l2m") or []:
        pm = _PERIOD.fullmatch(p.get("PeriodName") or "")
        if not pm:
            raise L2mError(f"{gid}: period {p.get('PeriodName')!r}")
        comment = " ".join(html.unescape(p.get("Comment") or "").split())
        res = _RESULT.search(comment)
        cp, dp = p.get("CP") or "", p.get("DP") or ""
        out.append({
            "game_id": gid,
            "game_date": (g.get("GameDate") or "")[:10],
            "home": home,
            "away": away,
            "home_id": g.get("HomeTeamId"),
            "away_id": g.get("AwayTeamId"),
            "period": int(pm.group(1)),
            "clock_sec": clock_seconds(p.get("PCTime") or ""),
            "rating": p.get("CallRatingName") or None,
            "call_type": p.get("CallType") or None,
            "cp": cp or None,
            "dp": dp or None,
            "cp_team": player_team(cp, comment, teams),
            "dp_team": player_team(dp, comment, teams),
            "difficulty": p.get("Difficulty") or None,
            "comment": comment,
            "challenge": bool(_CHALLENGE.search(comment)),
            "challenge_result": (("unsuccessful" if res.group(1) else "successful") if res else None),
            "pos_id": p.get("posID", p.get("posId")),
            "pos_team_id": p.get("posTeamId"),
        })
    return out


def load_batches(paths: list[Path]) -> tuple[list[dict], dict]:
    """Rows from console batch files; each game once (first copy kept), games answered 404 listed."""
    rows: list[dict] = []
    seen: set[str] = set()
    missing: list[str] = []
    dup = 0
    for path in paths:
        for g in json.loads(Path(path).read_text())["games"]:
            gid = g["game_id"]
            if g.get("status") != 200 or g.get("body") is None:
                missing.append(gid)
                continue
            if gid in seen:
                dup += 1
                continue
            body = json.loads(g["body"])
            got = plays(body)
            if body["game"][0]["GameId"] != gid:
                raise L2mError(f"{path}: body of {body['game'][0]['GameId']} saved under {gid}")
            seen.add(gid)
            rows.extend(got)
    return rows, {"games": len(seen), "missing": sorted(set(missing) - seen), "duplicates": dup}
