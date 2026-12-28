"""The per-challenge table and head coaches per team-game. Polars.

Sources by season: the league's per-challenge file, and for 2021-22 and 2022-23, for which none was found, the
basketballrelativity compilation. Every row is matched to the play-by-play's Coach Challenge review rows (same game and period,
clock within 5 s, one to one, closest first; then a looser pass: either side, a day apart, 30 s; then the same game and
challenging team when the pairing is unique), and review rows no row took are added from the play-by-play. The call type of
such a row depends on the outcome (an overturned foul leaves no foul row), so `type_from_log` is false for it.

Challenger in the play-by-play: the team of the last timeout row at the review's clock before it, else of a
"Coach Challenge" timeout after it, else the team called for the foul, else the team of the turnover.
Then the play-by-play's team replaces the log's where a Coach Challenge timeout row names it, hand-coded corrections
(challenger_adjudicated.csv) apply, and a team-game breaking the challenge rules takes the play-by-play's timeout team
where one change makes the game legal; a table with a team-game the rules forbid is refused (resolve_challengers).

Head coaches: the hoopR coaches files are snapshots at different times (file year is not the season), so a coach of the
team in file y or y + 1 is placed in the season by his technical fouls in the play-by-play; spans not covered stay
missing (see assign_coaches).
"""

import re
from datetime import date

from pathlib import Path

import polars as pl

from nbachallenge import data as d

CUP_FINALS = {date(2023, 12, 9), date(2024, 12, 17), date(2025, 12, 16)}  # not regular-season games; the compilation lists them
MATCH_SEC = 5.0
LOOSE_SEC = 30.0
TEAM_FIX = {"PHO": "PHX", "GS": "GSW", "NO": "NOP", "NOR": "NOP", "SA": "SAS", "NY": "NYK", "BRK": "BKN",
            "CHO": "CHA", "UTAH": "UTA", "UT": "UTA", "WSH": "WAS", "NJN": "BKN", "PAC": "IND"}
MONTHS = {"Oct": 10, "Nov": 11, "Dec": 12, "Jan": 1, "Feb": 2, "Mar": 3, "Jul": 7, "Aug": 8}
TIMEOUT_PATHS = ["timeout", "cc_timeout", "cc_timeout_after"]
PBP_COLS = ["won_pbp", "challenger_pbp", "challenger_path", "ctype_pbp", "n_foul_after", "foul_after_desc"]
TABLE_COLS = ["season", "game_id", "date", "period", "sec", "away", "home", "challenger", "challenger_src", "ctype", "type_from_log",
              "initial_call", "won", "ruling_desc", "source", "in_pbp", "oi", "match_pass", "outcome_agrees_pbp",
              "challenger_agrees_pbp", "challenger_pbp", "challenger_path", "ctype_pbp", "n_foul_after", "foul_after_desc"]


# expressions

def clock_sec(s: pl.Expr) -> pl.Expr:
    """'MM:SS.s', 'M:SS', ':SS' or 'HH:MM:SS' (minutes:seconds from the last two fields), in seconds to 0.1."""
    parts = s.str.strip_chars().str.split(":")
    mins = parts.list.get(-2, null_on_oob=True).replace("", "0").cast(pl.Float64, strict=False).fill_null(0)
    secs = parts.list.get(-1).cast(pl.Float64, strict=False)
    return (mins * 60 + secs).round(1)


def call_type(s: pl.Expr) -> pl.Expr:
    u = s.str.to_uppercase()
    return (pl.when(u.str.contains("FOUL")).then(pl.lit("foul"))
            .when(u.str.contains("GOALTEND|INTERFERENCE|^GT$|^BI$|GOALTENDING/BI")).then(pl.lit("gt_bi"))
            .when(u.str.contains("POSSESSION|BALL|^OB$|OOB|OUT")).then(pl.lit("oob"))
            .otherwise(pl.lit("other")))


def team(s: pl.Expr) -> pl.Expr:
    return s.str.strip_chars().str.to_uppercase().replace(TEAM_FIX)


# sources

def _official_rows(lines: list[str], season: str) -> tuple[list[dict], int]:
    rows, garbled_n = [], 0
    if season == "2019-20":
        pat = re.compile(r"^(\d{1,2})-([A-Z][a-z]{2}) ([A-Za-z]{2,3}) ([A-Za-z]{2,3}) (\S+) (\S+) ([A-Za-z]{3}) (Foul|OB|GT|BI) "
                         r"(Successful|Unsuccessful)\b", re.I)
        for ln in lines:
            m = pat.match(ln)
            if not m:
                continue
            dd, mon, away, home, per, tm, chal, typ, res = m.groups()
            mo = MONTHS[mon]
            ot = "OT" in per.upper()
            per_n = (4 + int(per[0]) if per[0].isdigit() else 5) if ot else int(per[0])
            rows.append({"date": date(2019 if mo >= 10 else 2020, mo, int(dd)), "away": away, "home": home, "period": per_n,
                         "clock": tm, "challenger": chal, "initial_call": "Foul" if typ.lower() == "foul" else typ.upper(),
                         "won": res == "Successful", "ruling_desc": None, "game_id_src": None})
    elif season == "2020-21":
        pat = re.compile(r"^(\d{2})/(\d{2})/(\d{4}) ([A-Z]{3}) ([A-Z]{3}) (.+?) ([A-Z]{3}) Challenge (Won|Lost) (\d) (\d{1,2}:\d{2}(?:\.\d)?)\b")
        # where the challenging team overflows into the call cell the PDF text interleaves the two
        # ("Home Team PosseNssYioKn" = Possession + NYK): the call word's letters in order, the rest is the team
        garbled = re.compile(r"^(\d{2})/(\d{2})/(\d{4}) ([A-Z]{3}) ([A-Z]{3}) ((?:Home|Away) Team|Basket) (\S+) Challenge (Won|Lost) (\d) "
                             r"(\d{1,2}:\d{2}(?:\.\d)?)\b")
        for ln in lines:
            m = pat.match(ln)
            if m:
                mo, dd, y, away, home, call, chal, res, per, tm = m.groups()
            else:
                g = garbled.match(ln)
                if not g:
                    continue
                mo, dd, y, away, home, first, tok, res, per, tm = g.groups()
                word = "Interference" if first == "Basket" else "Possession"
                i, rest = 0, []
                for ch in tok:
                    if i < len(word) and ch == word[i]:
                        i += 1
                    else:
                        rest.append(ch)
                if i != len(word) or len(rest) != 3:
                    continue
                call, chal = f"{first} {word}", "".join(rest)
                garbled_n += 1
            rows.append({"date": date(int(y), int(mo), int(dd)), "away": away, "home": home, "period": int(per), "clock": tm,
                         "challenger": chal, "initial_call": call, "won": res == "Won", "ruling_desc": None, "game_id_src": None})
    else:
        pat = re.compile(r"^(\d{2})/(\d{2})/(\d{4}) ([A-Z]{3}) ([A-Z]{3}) (Challenge of Called Foul|Challenge OOB|Challenge \S+) (.+?) "
                         r"(Overturned|Stands) (.+) ([A-Z]{3}) (Successful|Unsuccessful) (\d) (\d{1,2}:\d{2}(?:\.\d)?) (\S+)$")
        # a few rows leave the final ruling blank: the initial call is then one of the calls the file prints
        blank = re.compile(pat.pattern.replace("(.+?) (Overturned|Stands) (.+)", "((?:Defensive|Offensive|Loose Ball) Foul|(?:Home|Away) Team Ball|Jump Ball)()"
                                               " (.+)"))
        for ln in lines:
            m = pat.match(ln) or blank.match(ln)
            if not m:
                continue
            mo, dd, y, away, home, trig, call, _final, desc, chal, res, per, tm, link = m.groups()
            gid = re.search(r"/(00\d{8})_", link)
            rows.append({"date": date(int(y), int(mo), int(dd)), "away": away, "home": home, "period": int(per), "clock": tm,
                         "challenger": chal, "initial_call": f"{trig} | {call}", "won": res == "Successful", "ruling_desc": desc,
                         "game_id_src": gid.group(1) if gid else None})
    return rows, garbled_n


def parse_official(lines: list[str], season: str) -> tuple[pl.DataFrame, dict]:
    """Rows of an official per-challenge file (its text lines), and counts: rows, dated lines, interleaved rows."""
    rows, garbled_n = _official_rows(lines, season)
    schema = {"date": pl.Date, "away": pl.String, "home": pl.String, "period": pl.Int64, "clock": pl.String, "challenger": pl.String,
              "initial_call": pl.String, "won": pl.Boolean, "ruling_desc": pl.String, "game_id_src": pl.String}
    df = pl.DataFrame(rows, schema=schema)
    dated = sum(1 for ln in lines if re.match(r"^(\d{1,2}-[A-Z][a-z]{2}|\d{2}/\d{2}/\d{4})\s", ln))
    ct = (pl.when(pl.col("initial_call").str.contains("OOB")).then(pl.lit("oob"))
          .when(pl.col("initial_call").str.contains("Challenge of Called Foul")).then(pl.lit("foul"))
          .otherwise(call_type(pl.col("initial_call"))))
    df = df.with_columns(ct.alias("ctype"), clock_sec(pl.col("clock")).alias("sec"), team(pl.col("away")), team(pl.col("home")),
                         team(pl.col("challenger")))
    return df, {"rows": df.height, "dated_lines": dated, "garbled": garbled_n}


def regular_season(src: pl.DataFrame, first: date | None) -> pl.DataFrame:
    """Rows of an official file without those its link ties to another kind of game (001 preseason, 004 playoffs, 006 Cup
    final) and, where the link names no game, without those dated before the season's first game."""
    before = pl.lit(False) if first is None else pl.col("date") < first
    return src.filter(pl.when(pl.col("game_id_src").is_null()).then(~before).otherwise(pl.col("game_id_src").str.starts_with("002")))


LOG_TEAMS = Path(__file__).with_name("compilation_opponents.csv")


def log_team_fixes() -> pl.DataFrame:
    """Compilation rows that name the wrong opponent, hand-coded: the row (date, away, home, period, sec), the teams and
    the challenger of the game played (away_to, home_to, challenger_to), and the reason."""
    return pl.read_csv(LOG_TEAMS, try_parse_dates=True, schema_overrides={"period": pl.Int64, "sec": pl.Float64})


def fix_log_teams(src: pl.DataFrame) -> pl.DataFrame:
    """Compilation rows of one season with the teams of log_team_fixes() corrected. A line dated within the season's rows
    that does not key exactly one of them is refused."""
    first, last = src["date"].min(), src["date"].max()
    for r in log_team_fixes().filter(pl.col("date").is_between(first, last)).iter_rows(named=True):
        hit = pl.all_horizontal(pl.col(k) == r[k] for k in ("date", "away", "home", "period", "sec")).fill_null(False)
        n = src.filter(hit).height
        if n != 1:
            raise d.DataError(f"compilation_opponents.csv: {r['date']} {r['away']} {r['home']} {r['sec']} keys {n} rows")
        src = src.with_columns(pl.when(hit).then(pl.lit(r[f"{k}_to"])).otherwise(pl.col(k)).alias(k) for k in ("away", "home", "challenger"))
    return src


def drop_cup_finals(j: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """Log rows without those of an NBA Cup final, and their number; any other row without a game is refused."""
    lost = j.filter(pl.col("game_id").is_null())
    bad = lost.filter(~pl.col("date").is_in(list(CUP_FINALS)))
    if bad.height:
        raise d.DataError(f"log rows with no regular-season game: {bad.select('date', 'away', 'home').rows()[:10]}")
    return j.filter(pl.col("game_id").is_not_null()), lost.height


def _date_1920(s: str) -> date | None:
    m = re.match(r"^(\d{1,2})-([A-Z][a-z]{2})$", s.strip())
    if m:
        mo = MONTHS[m.group(2)]
        return date(2019 if mo >= 10 else 2020, mo, int(m.group(1)))
    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{2,4})$", s.strip())
    if m:
        y = int(m.group(3))
        return date(y + 2000 if y < 100 else y, int(m.group(1)), int(m.group(2)))
    return None


def parse_compilation(raw: str, season: str) -> pl.DataFrame:
    """Rows of a basketballrelativity file (its text)."""
    df = pl.read_csv(raw.encode(), infer_schema=False)
    df = df.filter(pl.col("Date").is_not_null() & (pl.col("Date").str.strip_chars() != ""))
    if season == "2019-20":
        per = pl.col("Period").str.extract(r"(\d)").cast(pl.Int64)
        df = df.with_columns(pl.col("Date").map_elements(_date_1920, return_dtype=pl.Date).alias("date"),
                             pl.when(pl.col("Period").str.contains("OT")).then(4 + per.fill_null(1)).otherwise(per).alias("period"),
                             pl.col("Challenge Type").alias("initial_call"), (pl.col("Result") == "Successful").alias("won"))
    else:
        dd = pl.col("Date").str.strip_chars()
        df = df.with_columns(
            pl.when(dd.str.contains(r"/\d{4}$")).then(dd.str.strptime(pl.Date, "%m/%d/%Y", strict=False))
            .otherwise(dd.str.strptime(pl.Date, "%m/%d/%y", strict=False)).alias("date"),
            pl.col("Period").str.extract(r"(\d+)").cast(pl.Int64).alias("period"),
            pl.col("Initial Call").alias("initial_call"), (pl.col("Outcome").str.strip_chars() == "Won").alias("won"))
    df = df.select("date", team(pl.col("Visiting")).alias("away"), team(pl.col("Home")).alias("home"), "period",
                   pl.col("Time").alias("clock"), team(pl.col("Challenging Team")).alias("challenger"), "initial_call", "won")
    return df.with_columns(call_type(pl.col("initial_call")).alias("ctype"), clock_sec(pl.col("clock")).alias("sec"),
                           pl.lit(None, pl.String).alias("ruling_desc"), pl.lit(None, pl.String).alias("game_id_src"))


# play-by-play

def pbp_challenges(p: pl.LazyFrame, teams: pl.DataFrame) -> pl.DataFrame:
    """Coach Challenge review rows with the inferred challenger, call type, outcome and fouls after the review.
    p: play-by-play rows with sec; teams: game_id, home, away (data.pbp_teams)."""
    ch = (p.filter((pl.col("action_type") == "Instant Replay") & pl.col("sub_type").str.contains("Coach Challenge"))
          .select("game_id", "period", "sec", pl.col("order_index").alias("oi"), pl.col("sub_type").alias("ruling")).collect())
    ctx = (p.join(ch.lazy().select("game_id", "period", "sec", "oi"), on=["game_id", "period", "sec"]).collect()
           .filter(pl.col("order_index") != pl.col("oi")))
    desc = pl.col("description").fill_null("").str.to_uppercase()
    ctx = ctx.with_columns(
        (pl.col("order_index") < pl.col("oi")).alias("before"),
        (pl.col("action_type") == "Timeout").alias("is_to"),
        (pl.col("sub_type") == "Coach Challenge").alias("is_cc"),
        pl.when(pl.col("is_foul").fill_null(False)).then(pl.lit(1))
        .when(desc.str.contains("GOALTENDING|BASKET INTERFERENCE")).then(pl.lit(2))
        .when(pl.col("action_type").is_in(["Turnover", "Violation"]) | desc.str.contains("OUT OF BOUNDS|OUT-OF-BOUNDS")).then(pl.lit(3))
        .otherwise(pl.lit(0)).alias("rel"))
    key = ["game_id", "oi"]
    hv = pl.col("location").is_in(["h", "v"])
    to_before = (ctx.filter(pl.col("before") & pl.col("is_to") & hv).sort("order_index")
                 .group_by(key).agg(pl.col("location").last().alias("loc_to"), pl.col("is_cc").last().alias("to_is_cc")))
    cc_after = (ctx.filter(~pl.col("before") & pl.col("is_to") & pl.col("is_cc") & hv).sort("order_index")
                .group_by(key).agg(pl.col("location").first().alias("loc_cc_after")))
    rel = (ctx.filter(pl.col("before") & (pl.col("rel") > 0)).sort("order_index")
           .group_by(key).agg(pl.col("rel").min().alias("rel"),  # foul (1) before GT/BI (2) before OOB/violation (3)
                              pl.col("location").filter(pl.col("rel") == 1).last().alias("loc_foul"),
                              pl.col("location").filter(pl.col("rel") == 3).last().alias("loc_tov")))
    after_foul = (ctx.filter(~pl.col("before") & pl.col("is_foul").fill_null(False) & (pl.col("sub_type") != "Technical")).sort("order_index")
                  .group_by(key).agg(pl.len().alias("n_foul_after"), pl.col("description").first().alias("foul_after_desc")))
    ch = (ch.join(to_before, on=key, how="left").join(cc_after, on=key, how="left").join(rel, on=key, how="left")
          .join(after_foul, on=key, how="left").join(teams.select("game_id", "home", "away"), on="game_id", how="left"))

    def side(loc: pl.Expr) -> pl.Expr:
        return pl.when(loc == "h").then(pl.col("home")).when(loc == "v").then(pl.col("away"))
    return ch.with_columns(
        pl.col("ruling").str.contains("Overturn").alias("won_pbp"),
        pl.col("rel").replace_strict({1: "foul", 2: "gt_bi", 3: "oob"}, default="unknown", return_dtype=pl.String).fill_null("unknown").alias("ctype_pbp"),
        pl.col("n_foul_after").fill_null(0).cast(pl.Int64),
        pl.coalesce(side(pl.col("loc_to")), side(pl.col("loc_cc_after")), side(pl.col("loc_foul")), side(pl.col("loc_tov"))).alias("challenger_pbp"),
        pl.when(pl.col("loc_to").is_not_null()).then(pl.when(pl.col("to_is_cc")).then(pl.lit("cc_timeout")).otherwise(pl.lit("timeout")))
        .when(pl.col("loc_cc_after").is_not_null()).then(pl.lit("cc_timeout_after"))
        .when(pl.col("loc_foul").is_not_null()).then(pl.lit("foul_team"))
        .when(pl.col("loc_tov").is_not_null()).then(pl.lit("turnover_team"))
        .otherwise(pl.lit("none")).alias("challenger_path"),
        pl.col("sec").alias("sec_pbp"),
    ).drop("loc_to", "to_is_cc", "loc_cc_after", "loc_foul", "loc_tov", "rel")


def technicals(p: pl.LazyFrame) -> pl.DataFrame:
    """game_id, person_id of technical fouls and ejections by people who play no other action in the game."""
    techs = (p.filter(((pl.col("action_type") == "Foul") & (pl.col("sub_type") == "Technical")) | (pl.col("action_type") == "Ejection"))
             .select("game_id", "person_id").collect())
    players = (p.filter(~pl.col("action_type").is_in(["Foul", "Ejection", "Instant Replay", "Timeout"]) & (pl.col("person_id").fill_null(0) > 0))
               .select("game_id", "person_id").unique().collect())
    return techs.filter(pl.col("person_id").is_not_null()).join(players, on=["game_id", "person_id"], how="anti")


# matching

def attach_games(src: pl.DataFrame, games: pl.DataFrame, pbp: pl.DataFrame) -> pl.DataFrame:
    """game_id by the source's link, else (date, away, home), else the unique game of these teams with a play-by-play
    challenge in the period within 5 s; game_path says which (ambiguous or none: no game)."""
    src = src.with_row_index("row")
    by_date = src.join(games.select("game_id", "date", "away", "home"), on=["date", "away", "home"], how="left").rename({"game_id": "gid_date"})
    by_date = by_date.with_columns(
        pl.coalesce("game_id_src", "gid_date").alias("game_id"),
        pl.when(pl.col("game_id_src").is_not_null()).then(pl.lit("link")).when(pl.col("gid_date").is_not_null()).then(pl.lit("date")).alias("game_path"))
    miss = by_date.filter(pl.col("game_id").is_null()).drop("game_id", "game_path", "gid_date")
    if miss.height:
        cand = (miss.join(pbp.select("game_id", "away", "home", "period", "sec_pbp"), on=["away", "home", "period"], how="inner")
                .filter((pl.col("sec") - pl.col("sec_pbp")).abs() <= MATCH_SEC)
                .group_by("row").agg(pl.col("game_id").unique().alias("gids")))
        one = pl.col("gids").list.len() == 1
        cand = cand.with_columns(pl.when(one).then(pl.col("gids").list.first()).alias("game_id"),
                                 pl.when(one).then(pl.lit("teams")).otherwise(pl.lit("ambiguous")).alias("game_path"))
        miss = miss.join(cand.select("row", "game_id", "game_path"), on="row", how="left")
        by_date = pl.concat([by_date.filter(pl.col("game_id").is_not_null()).drop("gid_date"), miss], how="diagonal_relaxed")
    else:
        by_date = by_date.drop("gid_date")
    return by_date.with_columns(pl.col("game_path").fill_null("none")).sort("row")


def _greedy(pairs: pl.DataFrame, d_col: str) -> list[tuple]:
    used_r, used_p, out = set(), set(), []
    for r, gid, oi, dist in pairs.select("row", "game_id", "oi", d_col).iter_rows():
        if r in used_r or (gid, oi) in used_p:
            continue
        used_r.add(r)
        used_p.add((gid, oi))
        out.append((r, gid, oi, dist))
    return out


def match_rows(src: pl.DataFrame, pbp: pl.DataFrame) -> pl.DataFrame:
    """One-to-one match of source rows (with row, game_id) to review rows in the same game and period, clock within
    5 s, closest pairs first; adds oi and dsec."""
    if "row" not in src.columns:
        src = src.with_row_index("row")
    pairs = (src.filter(pl.col("game_id").is_not_null()).select("row", "game_id", "period", "sec")
             .join(pbp.select("game_id", "period", "oi", "sec_pbp"), on=["game_id", "period"])
             .with_columns((pl.col("sec") - pl.col("sec_pbp")).abs().alias("dsec"))
             .filter(pl.col("dsec") <= MATCH_SEC).sort("dsec", "row", "oi"))
    m = pl.DataFrame([(r, oi, dist) for r, _, oi, dist in _greedy(pairs, "dsec")],
                     schema={"row": src.schema["row"], "oi": pl.Int64, "dsec": pl.Float64}, orient="row")
    return src.join(m, on="row", how="left")


def agreement(j: pl.DataFrame) -> pl.DataFrame:
    """By call type: rows, share matched to the play-by-play, and agreement of outcome, challenger (all inferred and
    timeout-row inferred) and call type on matched rows. j: matched rows joined to the review rows."""
    m = pl.col("oi").is_not_null()
    return (j.with_columns(m.alias("in_pbp")).group_by("ctype").agg(
        pl.len().alias("rows"), pl.col("in_pbp").mean().alias("match"),
        (pl.col("won") == pl.col("won_pbp")).filter(pl.col("in_pbp")).mean().alias("outcome_agree"),
        (pl.col("challenger") == pl.col("challenger_pbp")).filter(pl.col("in_pbp") & pl.col("challenger_pbp").is_not_null()).mean().alias("chal_agree"),
        (pl.col("challenger") == pl.col("challenger_pbp")).filter(pl.col("in_pbp") & pl.col("challenger_path").is_in(TIMEOUT_PATHS)).mean().alias("chal_agree_timeout"),
        (pl.col("ctype") == pl.col("ctype_pbp")).filter(pl.col("in_pbp") & (pl.col("ctype_pbp") != "unknown")).mean().alias("type_agree"))
        .sort("ctype"))


def with_pbp(j: pl.DataFrame, pbp: pl.DataFrame) -> pl.DataFrame:
    """Matched source rows joined to their review rows' fields."""
    j = j.drop([x for x in PBP_COLS if x in j.columns])
    return j.join(pbp.select("game_id", "oi", *PBP_COLS), on=["game_id", "oi"], how="left")


def loose_pass(j: pl.DataFrame, pbp: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Second and third passes for rows the strict pass left unmatched, against review rows no row took:
    (2) same teams either way round, date within a day (or unknown), same period, clock within 30 s, closest first;
    (3) the same game (the row's game, or a game of the challenging team within a day) and the same challenging team,
    period and clock ignored, kept only when the pairing is unique both ways. A row matched by either takes the review's
    period and clock. Returns rows with match_pass and the review fields, and counts."""
    j = j.with_columns(pl.when(pl.col("oi").is_not_null()).then(pl.lit("strict")).alias("match_pass"))
    un = j.filter(pl.col("oi").is_null()).select("row", "date", "away", "home", "period", "sec")
    avail = pbp.join(j.filter(pl.col("oi").is_not_null()).select("game_id", "oi"), on=["game_id", "oi"], how="anti").select(
        "game_id", "oi", pl.col("date").alias("date_p"), pl.col("away").alias("away_p"), pl.col("home").alias("home_p"), "period", "sec_pbp")
    near_day = pl.col("date").is_null() | pl.col("date_p").is_null() | ((pl.col("date") - pl.col("date_p")).dt.total_days().abs() <= 1)
    pairs = (un.join(avail, on="period")
             .filter(((pl.col("away") == pl.col("away_p")) & (pl.col("home") == pl.col("home_p")))
                     | ((pl.col("away") == pl.col("home_p")) & (pl.col("home") == pl.col("away_p"))))
             .filter(near_day)
             .with_columns((pl.col("sec") - pl.col("sec_pbp")).abs().alias("d")).filter(pl.col("d") <= LOOSE_SEC).sort("d", "row", "oi"))
    schema = {"row": j.schema["row"], "gid_l": pl.String, "oi_l": pl.Int64, "d_l": pl.Float64}
    lo = pl.DataFrame(_greedy(pairs, "d"), schema=schema, orient="row")
    un3 = un.join(lo.select("row"), on="row", how="anti").join(j.select("row", "game_id", "challenger"), on="row")
    av3 = avail.join(lo.select(pl.col("gid_l").alias("game_id"), pl.col("oi_l").alias("oi")), on=["game_id", "oi"], how="anti").join(
        pbp.select("game_id", "oi", "challenger_pbp"), on=["game_id", "oi"])
    p3 = (un3.join(av3.rename({"game_id": "gid_p", "period": "period_p"}), how="cross").filter(near_day)
          .filter((pl.col("game_id") == pl.col("gid_p")).fill_null(False) | (pl.col("challenger") == pl.col("away_p"))
                  | (pl.col("challenger") == pl.col("home_p")))
          .filter((pl.col("challenger") == pl.col("challenger_pbp")).fill_null(True)))
    p3 = p3.filter((pl.len().over("row") == 1) & (pl.len().over("gid_p", "oi") == 1))
    lo3 = p3.select("row", pl.col("gid_p").alias("gid_l"), pl.col("oi").alias("oi_l"), pl.lit(None, pl.Float64).alias("d_l"))
    info = {"unmatched": un.height, "loose": lo.height, "same_game_team": lo3.height}
    lo = pl.concat([lo.with_columns(pl.lit("loose").alias("pass_l")), lo3.with_columns(pl.lit("same_game_team").alias("pass_l"))])
    j = j.join(lo, on="row", how="left").with_columns(
        pl.coalesce("gid_l", "game_id").alias("game_id"), pl.coalesce("oi_l", "oi").alias("oi"), pl.coalesce("d_l", "dsec").alias("dsec"),
        pl.when(pl.col("oi_l").is_not_null()).then(pl.col("pass_l")).otherwise(pl.col("match_pass")).alias("match_pass"))
    # a source row that only these passes match has a wrong quarter or clock: the review row's stand
    j = with_pbp(j.drop("gid_l", "oi_l", "d_l", "pass_l"), pbp).join(
        pbp.select("game_id", "oi", pl.col("period").alias("period_r"), pl.col("sec_pbp").alias("sec_r")), on=["game_id", "oi"], how="left")
    late = pl.col("match_pass").is_in(["loose", "same_game_team"])
    j = j.with_columns(pl.when(late).then(pl.col("period_r")).otherwise(pl.col("period")).cast(j.schema["period"]).alias("period"),
                       pl.when(late).then(pl.col("sec_r")).otherwise(pl.col("sec")).cast(j.schema["sec"]).alias("sec"))
    return j.drop("period_r", "sec_r"), info


# the season table

def season_table(season: str, primary: str, j: pl.DataFrame, pbp: pl.DataFrame) -> pl.DataFrame:
    """The season's challenges: the primary log's rows (strictly matched: row, game_id, oi, dsec), passed through the
    looser matches, and the review rows no log row took. pbp: review rows with date, away, home."""
    j, _ = loose_pass(j, pbp)
    j, _ = drop_cup_finals(j)
    m = pl.col("oi").is_not_null()
    logrows = j.select(
        pl.lit(season).alias("season"), "game_id", "date", "period", "sec", "away", "home", "challenger", pl.lit("log").alias("challenger_src"),
        "ctype", pl.lit(True).alias("type_from_log"), "initial_call", "won", "ruling_desc", pl.lit(primary).alias("source"), m.alias("in_pbp"),
        "oi", "match_pass", pl.when(m).then(pl.col("won") == pl.col("won_pbp")).alias("outcome_agrees_pbp"),
        pl.when(m & pl.col("challenger_pbp").is_not_null()).then(pl.col("challenger") == pl.col("challenger_pbp")).alias("challenger_agrees_pbp"),
        "challenger_pbp", "challenger_path", "ctype_pbp", "n_foul_after", "foul_after_desc")
    rest = pbp.join(logrows.filter(pl.col("in_pbp")).select("game_id", "oi"), on=["game_id", "oi"], how="anti")
    pbprows = rest.select(
        pl.lit(season).alias("season"), "game_id", "date", "period", pl.col("sec_pbp").alias("sec"), "away", "home",
        pl.col("challenger_pbp").alias("challenger"), pl.col("challenger_path").alias("challenger_src"), pl.col("ctype_pbp").alias("ctype"),
        pl.lit(False).alias("type_from_log"), pl.lit(None, pl.String).alias("initial_call"), pl.col("won_pbp").alias("won"),
        pl.lit(None, pl.String).alias("ruling_desc"), pl.lit("pbp").alias("source"),
        pl.lit(True).alias("in_pbp"), "oi", pl.lit(None, pl.String).alias("match_pass"), pl.lit(None, pl.Boolean).alias("outcome_agrees_pbp"),
        pl.lit(None, pl.Boolean).alias("challenger_agrees_pbp"), "challenger_pbp", "challenger_path", "ctype_pbp", "n_foul_after", "foul_after_desc")
    return pl.concat([logrows.select(TABLE_COLS), pbprows.select(TABLE_COLS)], how="vertical_relaxed")


# the challenger: the rules on challenges per team and game

SECOND_FROM = "2023-24"  # a successful first challenge earns a second
CC_PATHS = ["cc_timeout", "cc_timeout_after"]
ADJUDICATED = Path(__file__).with_name("challenger_adjudicated.csv")
ADJ_FIELDS = {"challenger", "won", "period", "drop"}  # drop: a row that writes another row's review again


def illegal_sequences(ch: pl.DataFrame) -> pl.DataFrame:
    """Team-games whose challenges the rules forbid: before 2023-24 more than one; from 2023-24 more than two, or a
    second after a failed first. A game's challenges count across its periods (overtime adds none, as
    opportunities.availability counts them), in clock order. ch: season, game_id, period, sec, challenger, won; rows
    without a challenger are left out. Returns season, game_id, challenger, n, first_won."""
    s = (ch.filter(pl.col("challenger").is_not_null()).sort("game_id", "period", pl.col("sec").neg(), maintain_order=True)
         .group_by("season", "game_id", "challenger", maintain_order=True)
         .agg(pl.len().alias("n"), pl.col("won").first().fill_null(False).alias("first_won")))
    era2 = pl.col("season") >= SECOND_FROM
    return s.filter((~era2 & (pl.col("n") > 1)) | (era2 & ((pl.col("n") > 2) | ((pl.col("n") == 2) & ~pl.col("first_won")))))


def check_sequences(ch: pl.DataFrame) -> None:
    """Refuse a challenge table with a team-game the rules forbid (resolve it in challenger_adjudicated.csv)."""
    bad = illegal_sequences(ch)
    if bad.height:
        raise d.DataError(f"{bad.height} team-games break the challenge rules: {bad.select('game_id', 'challenger', 'n').rows()[:10]}")


def adjudications(path: Path = ADJUDICATED) -> pl.DataFrame:
    """Hand-coded corrections of challenge rows (game_id, period, sec: the row as built; field: challenger, won,
    period or drop, value true, for a duplicate row; value, empty for an unknown challenger; reason), for team-games the rules below do not resolve."""
    return pl.read_csv(path, schema={"game_id": pl.String, "period": pl.Int64, "sec": pl.Float64, "field": pl.String, "value": pl.String,
                                     "reason": pl.String})


def _adjudicate(ch: pl.DataFrame, adj: pl.DataFrame) -> pl.DataFrame:
    """ch (with _r) with each line of adj applied to the one row it keys; a line keying none or several is refused."""
    bad = sorted(set(adj["field"].to_list()) - ADJ_FIELDS)
    if bad:
        raise d.DataError(f"adjudications: unknown field {bad}")
    key = ch.select("_r", "game_id", "period", pl.col("sec").round(1))
    hit = adj.with_row_index("line").with_columns(pl.col("sec").round(1)).join(key, on=["game_id", "period", "sec"], how="left")
    n = hit.group_by("line").agg(pl.col("_r").drop_nulls().len().alias("k")).filter(pl.col("k") != 1).sort("line")
    if n.height:
        line, k = n.row(0)
        raise d.DataError(f"adjudication line {line + 1} matches {k} rows")
    for line in hit.iter_rows(named=True):
        r, f, v = line["_r"], line["field"], line["value"]
        if f == "drop":
            if v != "true":
                raise d.DataError(f"adjudication of drop: {v!r} is not true")
            ch = ch.filter(pl.col("_r") != r)
            continue
        if f == "challenger":
            val = pl.lit(v or None, pl.String)
        elif f == "won":
            if v not in ("true", "false"):
                raise d.DataError(f"adjudication of won: {v!r} is not true or false")
            val = pl.lit(v == "true")
        else:
            val = pl.lit(int(v), pl.Int64)
        ch = ch.with_columns(pl.when(pl.col("_r") == r).then(val).otherwise(pl.col(f)).alias(f),
                             pl.when(pl.col("_r") == r).then(pl.lit("adjudicated")).otherwise(pl.col("challenger_src")).alias("challenger_src"))
    return ch


def resolve_challengers(ch: pl.DataFrame, adj: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """The challenger of each challenge (challenger_log keeps the log's or the play-by-play's first reading).

    Where the log and the play-by-play name different teams, neither is reliably right: on the eight such window
    challenges with an L2M row, the report's account sides with the play-by-play five times and with the log three
    times. So the log's team stands except in three cases, in this order:
    1. the play-by-play has a "Timeout: Coach Challenge" row at the review's clock (challenger_path cc_timeout or
       cc_timeout_after): that row names the team charged with the challenge (challenger_src pbp_cc_timeout);
    2. a line of challenger_adjudicated.csv covers the row (adjudicated);
    3. the team-game breaks the challenge rules (illegal_sequences) and exactly one change of a log row to the
       play-by-play's team, inferred from a timeout row (challenger_path timeout, cc_timeout, cc_timeout_after), makes
       every team-game of that game legal (pbp_sequence). The fouling and turnover teams of the play-by-play are not
       used: on an overturned call they are the teams of the corrected call.
    Team-games still breaking the rules are refused by check_sequences."""
    ch = ch.with_row_index("_r").with_columns(pl.col("challenger").alias("challenger_log"))
    cc = (pl.col("challenger_src") == "log") & pl.col("challenger_path").is_in(CC_PATHS) & pl.col("challenger_pbp").is_not_null() \
        & (pl.col("challenger") != pl.col("challenger_pbp"))
    info = {"pbp_cc_timeout": int(ch.select(cc.fill_null(False).sum()).item())}
    ch = ch.with_columns(pl.when(cc).then(pl.col("challenger_pbp")).otherwise(pl.col("challenger")).alias("challenger"),
                         pl.when(cc).then(pl.lit("pbp_cc_timeout")).otherwise(pl.col("challenger_src")).alias("challenger_src"))
    ch = _adjudicate(ch, adj)
    info["adjudicated"] = int((ch["challenger_src"] == "adjudicated").sum())
    flips = []
    for gid in illegal_sequences(ch)["game_id"].unique().sort().to_list():
        g = ch.filter(pl.col("game_id") == gid)
        cand = g.filter((pl.col("challenger_src") == "log") & pl.col("challenger_path").is_in(TIMEOUT_PATHS) & pl.col("challenger_pbp").is_not_null()
                        & (pl.col("challenger") != pl.col("challenger_pbp")))
        ok = [(r, t) for r, t in cand.select("_r", "challenger_pbp").iter_rows()
              if illegal_sequences(g.with_columns(pl.when(pl.col("_r") == r).then(pl.lit(t)).otherwise(pl.col("challenger")).alias("challenger"))).height == 0]
        if len(ok) == 1:
            flips.append(ok[0])
    f = pl.DataFrame(flips, schema={"_r": ch.schema["_r"], "_t": pl.String}, orient="row")
    ch = ch.join(f, on="_r", how="left").with_columns(
        pl.coalesce("_t", "challenger").alias("challenger"),
        pl.when(pl.col("_t").is_not_null()).then(pl.lit("pbp_sequence")).otherwise(pl.col("challenger_src")).alias("challenger_src"))
    info["pbp_sequence"] = len(flips)
    return ch.sort("_r").drop("_r", "_t"), info


# game dates where the game logs end

def fill_dates(games: pl.DataFrame, known: pl.DataFrame) -> pl.DataFrame:
    """games with a missing date filled from known (game_id, date: the challenge log's rows linked to a game, the L2M
    reports' game dates). A game given two dates, or a date other than its own, is refused; games no source dates
    keep a null date."""
    k = known.drop_nulls().unique()
    two = k.group_by("game_id").len().filter(pl.col("len") > 1)["game_id"].to_list()
    if two:
        raise d.DataError(f"games with two dates: {sorted(two)[:10]}")
    out = games.join(k.rename({"date": "_d"}), on="game_id", how="left", maintain_order="left")
    clash = out.filter(pl.col("date").is_not_null() & pl.col("_d").is_not_null() & (pl.col("date") != pl.col("_d")))["game_id"].to_list()
    if clash:
        raise d.DataError(f"dates differ from the game's own: {clash[:10]}")
    return out.with_columns(pl.coalesce("date", "_d").alias("date")).drop("_d")


# head coaches

def team_games(games: pl.DataFrame, season: str) -> pl.DataFrame:
    """season, game_id, date, team_id, team, seq (0-based game number of the team in the season, by date then game_id)."""
    tg = pl.concat([games.select("game_id", "date", pl.col("home_id").alias("team_id"), pl.col("home").alias("team")),
                    games.select("game_id", "date", pl.col("away_id").alias("team_id"), pl.col("away").alias("team"))])
    return (tg.sort("team_id", "date", "game_id").with_columns(pl.int_range(pl.len()).over("team_id").alias("seq"))
            .with_columns(pl.lit(season).alias("season")).select("season", "game_id", "date", "team_id", "team", "seq"))


def sightings(techs: pl.DataFrame, games: pl.DataFrame, cand: pl.DataFrame, staff: pl.DataFrame, season: str) -> pl.DataFrame:
    """coach_id, team_id, game_id, season, listed: a technical by a person tied to a team of the game in the season's
    coaches files (y, y + 1). Listed (True): the team's head coach in those files or, for a team those files list no
    head coach for (hoopR's 2025 and 2026 files lack Chicago's), the head coach of its latest earlier file. Not listed
    (False): the team's assistant in those files who is a head coach in some file (an assistant promoted to interim:
    Splitter at Portland in 2025-26, listed there as an assistant and as Chicago's head coach in the 2027 file), unless he
    is a listed head coach of the season (Charles Lee, Boston's assistant in the 2024 file); later_head: the assistant
    is the same team's head coach in a later file (Christie at Sacramento). The
    play-by-play gives no team for a coach's technical, so the team comes from the listings, and a listing from another
    season does not count. Dropped when the person is tied to both teams."""
    y = int(season[:4])
    files = pl.col("file").is_in([y, y + 1])
    heads = cand.filter(files).select("team_id", "coach_id")
    teams = pl.concat([games["home_id"], games["away_id"]]).unique()
    earlier = cand.filter((pl.col("file") < y) & pl.col("team_id").is_in(teams.implode()) & ~pl.col("team_id").is_in(heads["team_id"].implode()))
    carried = earlier.filter(pl.col("file") == pl.col("file").max().over("team_id")).select("team_id", "coach_id")
    heads = pl.concat([heads, carried]).unique().with_columns(pl.lit(True).alias("listed"))
    later = cand.filter(pl.col("file") > y + 1).select("team_id", "coach_id").unique().with_columns(pl.lit(True).alias("later_head"))
    promoted = (staff.filter(files & pl.col("coach_id").is_in(cand["coach_id"].unique().implode())
                             & ~pl.col("coach_id").is_in(heads["coach_id"].implode())).select("team_id", "coach_id").unique()
                .with_columns(pl.lit(False).alias("listed")).join(later, on=["team_id", "coach_id"], how="left")
                .with_columns(pl.col("later_head").fill_null(False)))
    kk = pl.concat([heads.with_columns(pl.lit(False).alias("later_head")), promoted], how="diagonal")
    t = techs.filter(pl.col("person_id").is_in(kk["coach_id"].implode())).join(games.select("game_id", "home_id", "away_id"), on="game_id")
    t = (t.join(kk, left_on="person_id", right_on="coach_id")
         .filter((pl.col("team_id") == pl.col("home_id")) | (pl.col("team_id") == pl.col("away_id")))
         .select("game_id", pl.col("person_id").alias("coach_id"), "team_id", "listed", "later_head").unique())
    both = t.group_by("game_id", "coach_id").agg(pl.col("team_id").n_unique().alias("k")).filter(pl.col("k") > 1).select("game_id", "coach_id")
    return (t.join(both, on=["game_id", "coach_id"], how="anti").with_columns(pl.lit(season).alias("season"))
            .select("coach_id", "team_id", "game_id", "season", "listed", "later_head").sort("game_id", "coach_id"))


def assign_coaches(tg: pl.DataFrame, cand: pl.DataFrame, sight: pl.DataFrame) -> pl.DataFrame:
    """Head coach per team-game. tg: season, team_id, game_id, seq. A team-season whose coaches files (y, y + 1) and
    sightings name one coach gets him for every game (single). Otherwise each sighted coach covers his first to last
    sighting; the first sighted coach is extended back to the season start only if every coach of file y is sighted,
    the last forward to the end only if every coach of file y + 1 is (sightings, or sightings_partial when not), since
    an unsighted coach may have coached those games. A promoted assistant's sighting (listed False) inside the span of the listed
    coaches' sightings is ignored, and a promoted assistant needs two or more remaining sightings in the team-season,
    or one when he is the same team's head coach in a later file. Overlapping spans: conflict (all missing). 2026-27 has no
    game logs and some games stay undated (fill_dates), so a team with two candidates stays missing (missing_no_dates)."""
    names = cand.group_by("coach_id").agg(pl.col("coach_name").first())
    if "listed" not in sight.columns:
        sight = sight.with_columns(pl.lit(True).alias("listed"))
    if "later_head" not in sight.columns:
        sight = sight.with_columns(pl.lit(False).alias("later_head"))
    out = []
    for (season, tid), g in tg.sort("seq").group_by(["season", "team_id"], maintain_order=True):
        y = int(season[:4])
        file_y = set(cand.filter((pl.col("team_id") == tid) & (pl.col("file") == y))["coach_id"].to_list())
        file_y1 = set(cand.filter((pl.col("team_id") == tid) & (pl.col("file") == y + 1))["coach_id"].to_list())
        s = sight.filter((pl.col("season") == season) & (pl.col("team_id") == tid)).join(g.select("game_id", "seq"), on="game_id")
        lst = s.filter(pl.col("listed"))
        if lst.height:  # a promoted assistant's technical while the listed head coach is coaching is not a sighting
            s = s.filter(pl.col("listed") | ~pl.col("seq").is_between(lst["seq"].min(), lst["seq"].max()))
        # a promoted assistant counts with two or more technicals in the team-season, or one when he is the same team's
        # head coach in a later file; a single technical is otherwise weak evidence
        s = s.filter(pl.col("listed") | pl.col("later_head") | (pl.len().over("coach_id") >= 2))
        spans = s.group_by("coach_id").agg(pl.col("seq").min().alias("first"), pl.col("seq").max().alias("last")).sort("first", "coach_id")
        seqs = g["seq"].to_list()
        coach: dict[int, int | None] = {q: None for q in seqs}
        sighted = spans["coach_id"].to_list()
        everyone = file_y | file_y1 | set(sighted)
        path = "missing"
        if season == "2026-27" and len(everyone) > 1:
            path = "missing_no_dates"
        elif len(everyone) == 1:
            only = next(iter(everyone))
            coach = {q: only for q in seqs}
            path = "single"
        elif sighted:
            fs, ls = spans["first"].to_list(), spans["last"].to_list()
            if any(ls[i] >= fs[i + 1] for i in range(len(fs) - 1)):
                path = "conflict"
            else:
                open_start, open_end = bool(file_y - set(sighted)), bool(file_y1 - set(sighted))
                for i, cid in enumerate(sighted):
                    lo = fs[i] if (i > 0 or open_start) else min(seqs)
                    hi = ls[i] if (i < len(sighted) - 1 or open_end) else max(seqs)
                    for q in seqs:
                        if lo <= q <= hi:
                            coach[q] = cid
                path = "sightings_partial" if (open_start or open_end) else "sightings"
        out += [(season, tid, gid, q, coach[q], path) for gid, q in zip(g["game_id"].to_list(), seqs)]
    res = pl.DataFrame(out, schema={"season": pl.String, "team_id": pl.Int64, "game_id": pl.String, "seq": pl.Int64,
                                    "coach_id": pl.Int64, "coach_path": pl.String}, orient="row")
    return res.join(names, on="coach_id", how="left")


COACH_FILL = Path(__file__).with_name("coach_fill.csv")


def coach_fill() -> pl.DataFrame:
    """Head-coach spans for the team-games assign_coaches leaves missing, hand-coded from the head-coach rows of Pro Sports
    Transactions (PST: hired, promoted, fired, resigned) with the row each rests on. A game on the day of a mid-season change stays missing; a coach fired after
    the season keeps every game to its end. Interim coaches without a staff id (Mike Miller, NYK 2019-20; Kevin
    Ollie, BKN 2023-24) are not filled."""
    return pl.read_csv(COACH_FILL, schema_overrides={"coach_id": pl.Int64}, try_parse_dates=True)


def fill_coaches(tg: pl.DataFrame) -> pl.DataFrame:
    """Team-games (season, team, date, coach_id, coach_name, coach_path) with each missing head coach filled from the
    coach_fill() span covering its date (coach_path "pst"). A dated span also replaces a coach placed by technical
    fouls, since an assistant who is promoted later can receive one earlier (Bickerstaff, CLE 2019-20)."""
    f = coach_fill()
    hit = (tg.select("season", "team", "date").unique().join(f, on=["season", "team"])
           .filter(pl.col("date").is_between(pl.col("from_date"), pl.col("to_date")))
           .select("season", "team", "date", pl.col("coach_id").alias("f_id"), pl.col("coach_name").alias("f_name")))
    out = tg.join(hit, on=["season", "team", "date"], how="left", maintain_order="left")
    placed = pl.col("coach_path").str.starts_with("sightings") & (pl.col("coach_id") != pl.col("f_id"))
    fill = pl.col("f_id").is_not_null() & (pl.col("coach_id").is_null() | placed)
    return out.with_columns(pl.when(fill).then(pl.col("f_id")).otherwise(pl.col("coach_id")).alias("coach_id"),
                            pl.when(fill).then(pl.col("f_name")).otherwise(pl.col("coach_name")).alias("coach_name"),
                            pl.when(fill).then(pl.lit("pst")).otherwise(pl.col("coach_path")).alias("coach_path")).drop("f_id", "f_name")


# build

def build(inp: d.Inputs) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """The challenge table (all seasons), team-games with head coaches, and diagnostics per season."""
    cand, staff = d.coaches(inp), d.staff(inp)
    tables, tgs, sights, diag = [], [], [], {}
    for season in d.SEASONS:
        p = d.pbp(inp, season)
        teams = d.pbp_teams(p)
        games = d.games(inp, season, p)
        srcs, info = {}, {"games": games.height}
        if season in d.OFFICIAL:
            srcs["official"], info["official"] = parse_official(d.official_lines(inp, season), season)
            srcs["official"] = regular_season(srcs["official"], games["date"].min())
        if season in d.COMPILATION:
            srcs["compilation"] = fix_log_teams(parse_compilation(d.compilation_text(inp, season), season))
        if games["date"].null_count():  # no game logs (2026-27): dates from the challenge log's links and the L2M reports
            known = [d.l2m_dates(inp)]
            if "official" in srcs:
                known.append(srcs["official"].filter(pl.col("game_id_src").is_not_null()).select(pl.col("game_id_src").alias("game_id"), "date"))
            games = fill_dates(games, pl.concat(known))
            info["undated_games"] = games["date"].null_count()
        pbp = pbp_challenges(p, teams).join(games.select("game_id", "date"), on="game_id", how="left")
        info["pbp_rows"] = pbp.height
        tg = team_games(games, season)
        tgs.append(tg)
        sights.append(sightings(technicals(p), games, cand, staff, season))
        matched = {}
        for name, df in srcs.items():
            m = match_rows(attach_games(df, games, pbp), pbp)
            matched[name] = m
            info[f"agreement_{name}"] = agreement(with_pbp(m, pbp))
            info[f"game_path_{name}"] = dict(m.group_by("game_path").len().iter_rows())
        primary = "official" if "official" in matched else "compilation"
        tables.append(season_table(season, primary, matched[primary], pbp))
        diag[season] = info
    allc = pl.concat(tables, how="vertical_relaxed").sort("season", "date", "game_id", "period", pl.col("sec").neg(), "oi", nulls_last=True)
    allc, diag["challengers"] = resolve_challengers(allc, adjudications())
    check_sequences(allc)
    tg = pl.concat(tgs)
    hc = assign_coaches(tg.select("season", "team_id", "game_id", "seq"), cand, pl.concat(sights))
    tg = tg.join(hc.select("season", "team_id", "game_id", "coach_id", "coach_name", "coach_path"), on=["season", "team_id", "game_id"], how="left")
    return allc, fill_coaches(tg), diag
