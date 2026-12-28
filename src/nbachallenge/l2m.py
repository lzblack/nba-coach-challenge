"""Last Two Minute (L2M) graded calls. Polars.

Grades from the official reports (nbalabels.l2m). Regular season from 2019-20. The report files do not fill the team in favour. The
committing team is the player's team in the game's play-by-play (surname, when unique in the game); otherwise the team
the comment names (nbalabels.l2m).

Challengeable calls: graded CC or IC; a called foul (technical, flagrant, double, delay, defensive three seconds, clear
path and inbound fouls excluded) or, from 2021-22 (when officials stopped triggering out-of-bounds reviews in the last
two minutes), an out-of-bounds call; the team is the committing team (the call went against it).
"""

import re
from pathlib import Path

import polars as pl

from nbachallenge import data as d

OOB_FROM = "2021-22"
OOB_TEAMS = Path(__file__).with_name("out_of_bounds_teams.csv")
OOB_TYPES = ["Stoppage: Out-of-Bounds", "Turnover: Out of Bounds", "Turnover: Lost Ball Out of Bounds", "Turnover: Stepped out of Bounds",
             "Turnover: Out of Bounds - Bad Pass Turn", "Turnover: Out of Bounds Lost Ball", "Turnover: Out of Bounds - Lost Ball"]
FOUL_EXCLUDE = "Tech|Flagrant|Double|Delay|Defense 3 Second|Clear Path|Inbound"
COLS = ["game_id", "season", "period", "clock_sec", "rating", "call_type", "cp", "cp_team", "difficulty", "comment", "challenge",
        "challenge_result"]


def console_frame(rows: list[dict]) -> pl.DataFrame:
    """Rows of nbalabels.l2m (console files) with the season; call types with runs of spaces collapsed, N/A as missing."""
    df = pl.DataFrame(rows, infer_schema_length=None).with_columns(d.season_of_gid(pl.col("game_id")))
    ct = pl.col("call_type").cast(pl.String).str.replace_all(r"\s+", " ").str.strip_chars()
    return df.with_columns(pl.col("clock_sec").cast(pl.Float64), pl.col("period").cast(pl.Int64),
                           pl.when(ct.is_in(["", "N/A"])).then(None).otherwise(ct).alias("call_type"))


_PDF_PLAY = re.compile(r"^Q(\d+) (\d{2}):(\d{2}(?:\.\d+)?) (.*?) ?(CC|IC|CNC|INC)(?: Video)?$")
_PDF_NOISE = re.compile(r"^(\d{2}:\d{2}\.\d|Period Time|Common |For more|Event Assessments|other information|\(CC = |\d+$|\d+/\d+/\d{4}|Below is|.* @ )")
_SUFFIX = {"Jr.", "Sr.", "II", "III", "IV"}


def pdf_rows(text: str, game_id: str, call_types: list[str]) -> list[dict]:
    """Graded plays of an official L2M report published only as a PDF (two 2019-20 games whose JSON report answers
    403), in the console layout. The call type is the longest known type the play line starts with; the committing
    player is the name up to the first surname tagged "(ABC)" in the comment (with a Jr./Sr./II suffix), and his team
    that tag. The PDFs carry no difficulty label."""
    rows: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        m = _PDF_PLAY.match(line)
        if m:
            mid = m.group(4)
            ct = max((c for c in call_types if mid == c or mid.startswith(c + " ")), key=len, default=None)
            rows.append({"game_id": game_id, "period": int(m.group(1)), "clock_sec": int(m.group(2)) * 60 + float(m.group(3)),
                         "rating": m.group(5), "call_type": ct, "players": mid[len(ct):].strip() if ct else mid, "comment": "",
                         "difficulty": None, "challenge": False, "challenge_result": None})
        elif rows and line.startswith("Comment:"):
            rows[-1]["comment"] = line[len("Comment:"):].strip()
        elif rows and rows[-1]["comment"] and line and not _PDF_NOISE.match(line):
            rows[-1]["comment"] += " " + line
    for r in rows:
        toks, tag = r.pop("players").split(), re.search(r"([A-Z][\w.'-]*(?: [A-Z][\w.'-]*)?)(?:'s|')? \(([A-Z]{2,3})\)", r["comment"])
        r["cp"], r["cp_team"] = None, None
        if toks and tag:
            sur = re.sub(r"'s?$", "", tag.group(1).split()[-1])
            k = next((i for i, w in enumerate(toks) if w == sur), None)
            if k is not None:
                k += 1 if k + 1 < len(toks) and toks[k + 1] in _SUFFIX else 0
                r["cp"], r["cp_team"] = " ".join(toks[:k + 1]), tag.group(2)
        r["challenge"] = bool(re.search(r"(?i)coach.s challenge", r["comment"]))
        res = re.search(r"(?i)was deemed (un)?successful", r["comment"])
        r["challenge_result"] = ("unsuccessful" if res.group(1) else "successful") if res else None
    return rows


def _plain(name: pl.Expr) -> pl.Expr:
    """A name without accents."""
    return name.str.normalize("NFKD").str.replace_all(r"\p{M}", "")


def _ascii(name: pl.Expr) -> pl.Expr:
    """A name without its letters outside ASCII; the reports print a lost letter as "?"."""
    return name.str.normalize("NFC").str.replace_all(r"[^\x00-\x7F]|\?", "")


def roster(p: pl.LazyFrame, games: list[str]) -> pl.DataFrame:
    """game_id, surname, team_tricode: play-by-play surnames, by their accentless and their ASCII form, that belong to
    one team in the game."""
    r = (p.filter(pl.col("game_id").is_in(games) & pl.col("player_name").is_not_null() & (pl.col("team_tricode") != ""))
         .select("game_id", pl.col("player_name").alias("surname"), "team_tricode").unique().collect())
    r = pl.concat([r.with_columns(f(pl.col("surname")).alias("surname")) for f in (_plain, _ascii)]).unique()
    return (r.group_by("game_id", "surname").agg(pl.col("team_tricode").n_unique().alias("k"), pl.col("team_tricode").first())
            .filter(pl.col("k") == 1).drop("k"))


def fill_teams(l2m: pl.DataFrame, rost: pl.DataFrame, names: dict[str, str] | None = None) -> pl.DataFrame:
    """Committing team: the team named instead of a player ("Grizzlies", as many out-of-bounds calls do; `names` gives
    the abbreviation), if it plays in the game; else the team of the player's surname in the game's play-by-play (all
    words after the first name, else the last word), when unique; otherwise the team the comment names. The play-by-play comes before the comment because comments sometimes write the wrong team after a name
    (Holmes (OKC) for a Sacramento player, game 0021900365)."""
    lost = pl.col("cp").str.contains("?", literal=True)
    cp = pl.when(lost).then(_ascii(pl.col("cp"))).otherwise(_plain(pl.col("cp")))
    x = l2m.with_row_index("_rid").with_columns(cp.str.split(" ").list.slice(1).list.join(" ").alias("s1"), cp.str.split(" ").list.last().alias("s2"),
                                                pl.col("cp").replace_strict(names or {}, default=None, return_dtype=pl.String).alias("named"))
    playing = rost.select("game_id", pl.col("team_tricode").alias("named")).unique().with_columns(pl.lit(True).alias("plays"))
    return (x.join(rost.rename({"surname": "s1", "team_tricode": "t1"}), on=["game_id", "s1"], how="left")
            .join(rost.rename({"surname": "s2", "team_tricode": "t2"}), on=["game_id", "s2"], how="left")
            .join(playing, on=["game_id", "named"], how="left")
            .with_columns(pl.coalesce(pl.when(pl.col("plays")).then(pl.col("named")), "t1", "t2", "cp_team").alias("cp_team"))
            .sort("_rid").drop("s1", "s2", "t1", "t2", "named", "plays", "_rid"))


def oob_teams() -> pl.DataFrame:
    """Out-of-bounds calls whose report lists, as the committing party, not the team the call went against: hand-coded
    from the comments of every incorrect out-of-bounds call (the team that should have had the ball) and of the correct
    ones whose comment names another team (the team that touched the ball last). An empty team: not an out-of-bounds
    call. listed: the team as read before the correction."""
    return pl.read_csv(OOB_TEAMS, schema_overrides={"game_id": pl.String, "period": pl.Int64, "clock_sec": pl.Float64})


def correct_oob_teams(x: pl.DataFrame, hand: pl.DataFrame) -> pl.DataFrame:
    """x with the committing team of each call listed in hand replaced. A line that does not key one out-of-bounds call
    of the listed team is refused."""
    x = x.with_row_index("_rid")
    for r in hand.iter_rows(named=True):
        hit = x.filter((pl.col("game_id") == r["game_id"]) & (pl.col("period") == r["period"]) & ((pl.col("clock_sec") - r["clock_sec"]).abs() < 0.05)
                       & pl.col("call_type").is_in(OOB_TYPES) & (pl.col("cp_team") == r["listed"]))
        if hit.height != 1:
            raise d.DataError(f"out_of_bounds_teams.csv: {r['game_id']} {r['clock_sec']} keys {hit.height} rows")
        x = x.with_columns(pl.when(pl.col("_rid") == hit["_rid"][0]).then(pl.lit(r["team"], pl.String)).otherwise(pl.col("cp_team")).alias("cp_team"))
    return x.drop("_rid")


def challengeable(l2m: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """Challengeable calls with kind (foul, oob) and team (the committing team); and the number dropped because the
    committing team is unknown. Take fouls (type "Foul: Personal Take", or a comment saying "take foul") are not
    challengeable calls: a team commits them on purpose and no coach challenges one."""
    take = (pl.col("call_type") == "Foul: Personal Take") | pl.col("comment").str.to_lowercase().str.contains("take foul").fill_null(False)
    foul = pl.col("call_type").str.starts_with("Foul:") & ~pl.col("call_type").str.contains(FOUL_EXCLUDE) & ~take
    oob = pl.col("call_type").is_in(OOB_TYPES) & (pl.col("season") >= OOB_FROM)
    cand = (l2m.filter(pl.col("rating").is_in(["CC", "IC"]) & (foul | oob).fill_null(False))
            .with_columns(pl.when(foul).then(pl.lit("foul")).otherwise(pl.lit("oob")).alias("kind")))
    return cand.filter(pl.col("cp_team").is_not_null()).rename({"cp_team": "team"}), int(cand["cp_team"].null_count())


def build(inp: d.Inputs) -> tuple[pl.DataFrame, dict]:
    """All graded regular-season L2M rows (committing teams filled), and diagnostics."""
    rows, info = d.l2m_console(inp)
    types = sorted({r["call_type"] for r in rows if r.get("call_type")})
    pdfs = d.l2m_pdf_texts(inp)
    for gid, text in pdfs.items():
        rows = rows + pdf_rows(text, gid, types)
    info = info | {"pdf_games": sorted(pdfs)}
    diag = {"console": info | {"rows": len(rows)}}
    x = console_frame(rows).select(COLS).with_columns(pl.lit("console").alias("src")).filter(
        pl.col("game_id").str.starts_with("002") & (pl.col("season") >= d.SEASONS[0]))
    need = x.filter(pl.col("cp").is_not_null())
    parts = []
    for s in sorted(need["season"].unique().to_list()):
        parts.append(roster(d.pbp(inp, s), need.filter(pl.col("season") == s)["game_id"].unique().to_list()))
    if parts:
        before = x["cp_team"]
        x = fill_teams(x, pl.concat(parts), d.team_names(inp))
        diag["team_from_play_by_play_differs"] = int((before.is_not_null() & (before != x["cp_team"])).fill_null(False).sum())
        x = correct_oob_teams(x, oob_teams())
        diag["team_by_hand"] = oob_teams().height
    diag["by_season"] = x.group_by("season", "src").agg(pl.col("game_id").n_unique().alias("games"), pl.len().alias("rows"),
                                                         (pl.col("rating") == "IC").sum().alias("IC")).sort("season", "src")
    return x, diag
