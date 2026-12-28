"""Print every step from the raw files to the main sample with its count: files checked against their sha256, rows read,
the source that leads in each season, each rule with the rows it removes or changes, and each hand-coded decision. The
steps are recomputed from the inputs and compared with the built tables; a difference is an error. Polars.

Usage: python -I -m nbachallenge.audit data/challenges data/gamelogs [<output file>]
"""

import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import polars as pl

from nbachallenge import challenges as c
from nbachallenge import data as d
from nbachallenge import l2m as l2
from nbachallenge import opportunities as op

SEASON_COLS = ["leading source", "rows read", "not regular season (id in the file's link, or date)", "NBA Cup final", "rows kept", "matched within 5 s",
               "matched within 30 s", "matched by game and team", "not in the play-by-play", "added from the play-by-play", "challenges",
               "outcome differs from the play-by-play", "challenger differs from the one read from the play-by-play"]


def files_used(pins: dict[str, dict[str, str]]) -> list[tuple[str, str, list[str]]]:
    """(pin group, folder, file names) of every file the pipeline reads."""
    h = sorted(pins["hoopr"])
    logs = [f"{w}_{s}_Regular.csv" for w in ("P", "T") for s in d.MAIN_SEASONS]
    return [("hoopr", "hoopr", [n for n in h if not n.startswith("officials")]), ("hoopr", "officials", [n for n in h if n.startswith("officials")]),
            ("official", "official", sorted(pins["official"])), ("brc", "brc", sorted(pins["brc"])),
            ("l2m_console", "l2m_official", sorted(pins["l2m_console"])), ("gamelogs", "gamelogs", logs)]


def check_files(inp: d.Inputs) -> list[tuple[str, int]]:
    """Files per folder whose sha256 matches the pin (a mismatch is refused)."""
    out = []
    for group, folder, names in files_used(inp.pins):
        base = inp.gamelogs if group == "gamelogs" else inp.root / folder
        out.append((folder, len(d.verified(base, inp.pins[group], names))))
    return out


# challenges

def season_steps(season: str, primary: str, read: int, matched: pl.DataFrame, pbp: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """The season's challenges (challenges.season_table) and the counts of its steps. read: rows of the leading file;
    matched: its regular-season rows after the strict match."""
    loose, _ = c.loose_pass(matched, pbp)
    kept, cup = c.drop_cup_finals(loose)
    t = c.season_table(season, primary, matched, pbp)
    by = dict(kept.group_by("match_pass").len().iter_rows())
    added = t.filter(~pl.col("type_from_log")).height
    if kept.height + added != t.height:
        raise d.DataError(f"{season}: {kept.height} rows kept and {added} added do not make {t.height}")
    return t, dict(zip(SEASON_COLS, [primary, read, read - matched.height, cup, kept.height, by.get("strict", 0), by.get("loose", 0),
                                     by.get("same_game_team", 0), by.get(None, 0), added, t.height,
                                     int((~t["outcome_agrees_pbp"]).sum()), int((~t["challenger_agrees_pbp"]).sum())], strict=True))


def challenge_steps(inp: d.Inputs) -> tuple[pl.DataFrame, dict[str, dict]]:
    """The challenge table before the challengers are resolved, and the counts per season."""
    tables, steps = [], {}
    for season in d.SEASONS:
        p = d.pbp(inp, season)
        games = d.games(inp, season, p)
        if season in d.OFFICIAL:
            primary, (src, info) = "official", c.parse_official(d.official_lines(inp, season), season)
            read, unread = src.height, info["dated_lines"] - src.height
            src = c.regular_season(src, games["date"].min())
        else:
            primary, src = "compilation", c.fix_log_teams(c.parse_compilation(d.compilation_text(inp, season), season))
            read, unread = src.height, 0
        if unread:
            raise d.DataError(f"{season}: {unread} dated lines of the league's file were not read")
        if games["date"].null_count():
            linked = src.filter(pl.col("game_id_src").is_not_null()).select(pl.col("game_id_src").alias("game_id"), "date")
            games = c.fill_dates(games, pl.concat([d.l2m_dates(inp), linked]))
        pbp = c.pbp_challenges(p, d.pbp_teams(p)).join(games.select("game_id", "date"), on="game_id", how="left")
        t, steps[season] = season_steps(season, primary, read, c.match_rows(c.attach_games(src, games, pbp), pbp), pbp)
        steps[season] = {"games": games.height, "review rows in the play-by-play": pbp.height} | steps[season]
        tables.append(t)
    return pl.concat(tables, how="vertical_relaxed").sort("season", "date", "game_id", "period", pl.col("sec").neg(), "oi", nulls_last=True), steps


def decisions(before: pl.DataFrame, adj: pl.DataFrame) -> pl.DataFrame:
    """Each line of challenger_adjudicated.csv with the value it replaces. before: the table as built from the sources."""
    row = pl.col("challenger_path").is_in(c.CC_PATHS) & (pl.col("challenger") != pl.col("challenger_pbp"))
    chal = pl.when(row.fill_null(False)).then(pl.format("{} ({} by the timeout row)", "challenger", "challenger_pbp")).otherwise("challenger")
    k = before.select("game_id", "period", pl.col("sec").round(1), chal.alias("_challenger"), pl.col("won").cast(pl.String).alias("_won"))
    x = adj.with_columns(pl.col("sec").round(1)).join(k, on=["game_id", "period", "sec"], how="left", maintain_order="left")
    old = (pl.when(pl.col("field") == "challenger").then("_challenger").when(pl.col("field") == "won").then("_won")
           .when(pl.col("field") == "period").then(pl.col("period").cast(pl.String)).otherwise(pl.lit("row kept")))
    new = pl.when(pl.col("field") == "drop").then(pl.lit("row removed")).otherwise(pl.col("value").replace("", None))
    return x.select("game_id", "period", "sec", "field", old.fill_null("unknown").alias("old"), new.fill_null("unknown").alias("new"), "reason")


# graded calls and opportunities

def call_steps(rows: pl.DataFrame) -> list[tuple[str, int]]:
    """From the graded plays of the L2M reports to the challengeable calls (l2m.challengeable), one rule at a time."""
    ct = pl.col("call_type").fill_null("")
    call = rows.filter(pl.col("rating").is_in(["CC", "IC"]).fill_null(False))
    foul, oob = ct.str.starts_with("Foul:"), ct.is_in(l2.OOB_TYPES)
    kind = call.filter(foul | oob)
    excluded = foul & ct.str.contains(l2.FOUL_EXCLUDE)
    a = kind.filter(~excluded)
    take = (ct == "Foul: Personal Take") | pl.col("comment").str.to_lowercase().str.contains("take foul").fill_null(False)
    b = a.filter(~(foul & take))
    e = b.filter(~(oob & (pl.col("season") < l2.OOB_FROM)))
    cand, no_team = l2.challengeable(rows)
    if e.height - no_team != cand.height:
        raise d.DataError(f"the steps leave {e.height - no_team} challengeable calls, l2m.challengeable {cand.height}")
    return [("graded plays", rows.height), ("  removed: non-calls and plays without a grade", call.height - rows.height),
            ("  removed: neither a foul nor an out-of-bounds call", kind.height - call.height),
            ("  removed: technical, flagrant, double, delay, three-second, clear-path and inbound fouls", a.height - kind.height),
            ("  removed: take fouls", b.height - a.height), ("  removed: out-of-bounds calls before 2021-22 (not challengeable in the last two minutes)", e.height - b.height),
            ("  removed: committing team not read", -no_team), ("challengeable calls", cand.height)]


def trial_steps(cand: pl.DataFrame, ch: pl.DataFrame, diag: dict) -> list[tuple[str, int]]:
    """From the challengeable calls and the challenges to the trials of opportunities.build. ch: with_kind challenges in
    the games with a report; diag: opportunities.build's counts."""
    near = op.near_rows(cand, ch)
    un = op.unchallenged(cand, near)
    window = ch.filter(op.in_window())
    cw = op.challenged(ch, near)
    kept = un.height - diag["unreversible_dropped"]
    if kept + cw.height - diag["fouls_not_on_team_dropped"] != diag["trials"]:
        raise d.DataError("the steps do not make the trials")
    return [("  removed: at the clock of a challenge (within 1.5 s), counted there", -near["rid"].n_unique()),
            ("  removed: the comment cites a coach's challenge", un.height - cand.height + near["rid"].n_unique()),
            ("  removed by hand: the correct call was no better for the team (unreversible_misses.csv)", -diag["unreversible_dropped"]),
            ("unchallenged calls", kept), ("challenges in the last two minutes of these games", window.height),
            ("  removed: out-of-bounds challenges before 2021-22", cw.height - window.height),
            ("  removed: unchallenged fouls without a foul by the team in the play-by-play within 3 s", -diag["fouls_not_on_team_dropped"]),
            ("calls in the last two minutes, challenged or not", diag["trials"])]


def sample_steps(tr: pl.DataFrame) -> list[tuple[str, int]]:
    """From the trials to the main sample (opportunities.sample), one condition at a time."""
    known = pl.col("kind").is_in(["foul", "oob"]) | pl.col("kind_l2m").is_in(["foul", "oob"]).fill_null(False)
    out, x = [], tr
    for lab, keep in (("season 2026-27", pl.col("season").is_in(d.MAIN_SEASONS)), ("no head coach known", pl.col("coach_id").is_not_null()),
                      ("the coach held no challenge", pl.col("ch_left")), ("neither a foul nor an out-of-bounds call, or call type unknown", known)):
        y = x.filter(keep)
        out.append((f"  removed: {lab}", y.height - x.height))
        x = y
    out.append(("opportunities, challenge held", x.height))
    y = x.filter(pl.col("to_left") >= 1)
    out += [("  removed: the team held no timeout", y.height - x.height), ("opportunities, challenge and timeout held (main sample)", y.height)]
    s = op.sample(tr, d.MAIN_SEASONS, timeout=True)
    if s.height != y.height:
        raise d.DataError(f"the steps leave {y.height} opportunities, opportunities.sample {s.height}")
    sig, chd = pl.col("signal"), pl.col("challenged")
    out += [(f"  {lab}", s.filter(e).height) for lab, e in (("incorrect, challenged", sig & chd), ("incorrect, not challenged", sig & ~chd),
                                                            ("correct, challenged", ~sig & chd), ("correct, not challenged", ~sig & ~chd))]
    held = (pl.col("n_prior") == 0) | ((pl.col("season") >= op.ERA2) & (pl.col("n_prior") == 1) & (pl.col("won_prior") == 1))
    out += [("  challenged and kept although the count of challenges leaves none", s.filter(chd & ~held).height),
            ("  call type taken from the L2M report", s.join(tr.filter(~pl.col("kind").is_in(["foul", "oob"])), on="tid", how="semi").height),
            ("  removed for Section 6: no previous challenge in the season", s.filter(pl.col("prev_won").is_not_null()).height - s.height),
            ("  with a previous outcome", s.filter(pl.col("prev_won").is_not_null()).height), ("  games", s["game_id"].n_unique()), ("  head coaches", s["coach_id"].n_unique())]
    return out


def source_steps(main: pl.DataFrame, ch: pl.DataFrame) -> list[tuple[str, int]]:
    """Where the main sample's challenges and head coaches come from. ch: the challenge table."""
    x = main.filter(pl.col("challenged")).select("game_id", "period", pl.col("clock_sec").alias("sec"), pl.col("team").alias("challenger")).join(
        ch, on=["game_id", "period", "sec", "challenger"], how="left")
    timeout = (pl.col("challenger_src") == "log") & pl.col("challenger_path").is_in(c.TIMEOUT_PATHS) & (pl.col("challenger") != pl.col("challenger_pbp"))
    n = dict(main.group_by("coach_path").len().iter_rows())
    return [("  challenges from the play-by-play alone", x.filter(~pl.col("type_from_log")).height),
            ("  challenges whose source and play-by-play give different outcomes, the source's kept", x.filter(~pl.col("outcome_agrees_pbp")).height),
            ("  challenges whose source and timeout row name different teams, the source's kept", x.filter(timeout).height),
            ("  opportunities whose coach is placed by technical fouls", main.height - n.get("single", 0) - n.get("pst", 0)),
            ("  opportunities whose coach comes from coach_fill.csv", n.get("pst", 0))]


@contextmanager
def without_unreversible() -> Iterator[None]:
    """opportunities.build as if unreversible_misses.csv were empty."""
    keep = op.unreversible
    op.unreversible = lambda: keep().clear()
    try:
        yield
    finally:
        op.unreversible = keep


def unreversible_status(listed: pl.DataFrame, without: pl.DataFrame) -> pl.DataFrame:
    """Each line of unreversible_misses.csv with where the call would be if it were not listed. without: the trials built
    without the list."""
    keys = ["game_id", "period", "clock_sec", "team", "call_type"]
    un = without.filter(~pl.col("challenged")).with_columns(pl.col("clock_sec").round(1))
    main = op.sample(un, d.MAIN_SEASONS, timeout=True)
    st = pl.concat([main.select(keys).unique().with_columns(pl.lit("main sample").alias("without the decision")),
                    un.join(main.select("tid"), on="tid", how="anti").select(keys).unique().with_columns(pl.lit("outside the main sample").alias("without the decision"))])
    return (listed.with_columns(pl.col("clock_sec").round(1)).join(st, on=keys, how="left", maintain_order="left")
            .with_columns(pl.col("without the decision").fill_null("removed by another rule")))


# head coaches

def fill_counts(tg: pl.DataFrame, fill: pl.DataFrame) -> pl.DataFrame:
    """Team-games each span of coach_fill.csv fills."""
    x = tg.filter(pl.col("coach_path") == "pst").select("season", "team", "date", "coach_id")
    n = (x.join(fill, on=["season", "team", "coach_id"]).filter(pl.col("date").is_between(pl.col("from_date"), pl.col("to_date")))
         .group_by("season", "team", "coach_id", "from_date").len("team-games"))
    return (fill.join(n, on=["season", "team", "coach_id", "from_date"], how="left", maintain_order="left").with_columns(pl.col("team-games").fill_null(0)))


def lines(title: str, rows: list[tuple[str, int | str]]) -> str:
    return "\n".join([title] + [f"  {lab}: {v:,}" if isinstance(v, int) else f"  {lab}: {v}" for lab, v in rows])


def table(title: str, df: pl.DataFrame) -> str:
    """title and df as tab-separated text."""
    return title + "\n" + df.write_csv(separator="\t", null_value="").rstrip()


def audit(inp: d.Inputs) -> str:
    built = {n: pl.read_parquet(inp.root / "pipeline" / f"{n}.parquet") for n in ("challenges", "team_games", "trials")}
    out = [lines("1. Files read, each equal to its sha256 in inputs.json", check_files(inp))]
    before, steps = challenge_steps(inp)
    out.append(table("2. Challenges by season (rows)", pl.DataFrame({"": list(next(iter(steps.values())))} | {s: [str(v) for v in x.values()] for s, x in steps.items()})))
    adj, fill = c.adjudications(), c.coach_fill()
    after, info = c.resolve_challengers(before, adj)
    if not after.equals(built["challenges"]):
        raise d.DataError("the challenge table differs from the built one")
    tp = pl.col("challenger_path").is_in(c.TIMEOUT_PATHS) & (pl.col("challenger") != pl.col("challenger_pbp"))
    by_hand = before.join(adj.filter(pl.col("field") == "won"), on=["game_id", "period", "sec"], how="semi")
    outcomes = int((~before["outcome_agrees_pbp"]).sum()) - int((~by_hand["outcome_agrees_pbp"]).sum())
    out.append(lines("3. Challenges, all seasons", [
        ("rows", before.height), ("  removed by hand", after.height - before.height), ("challenges", after.height),
        ("  2019-20 to 2025-26", after.filter(pl.col("season").is_in(d.MAIN_SEASONS)).height),
        ("  challenger unknown", after["challenger"].null_count()),
        ("  opponent and challenger corrected by hand, compilation rows naming the wrong opponent (compilation_opponents.csv)", c.log_team_fixes().height),
        ("  challenger from a timeout row labeled as a coach's challenge", info["pbp_cc_timeout"]),
        ("  challenger, outcome or period set by hand (challenger_adjudicated.csv)", info["adjudicated"]),
        ("  challenger from the timeout row where the source's team breaks the limit on challenges", info["pbp_sequence"]),
        ("  source's challenger kept against the play-by-play's timeout row", after.filter((pl.col("challenger_src") == "log") & tp).height),
        ("  source's outcome kept against the play-by-play's ruling", outcomes)]))
    tg = built["team_games"].filter(pl.col("season").is_in(d.MAIN_SEASONS))
    paths = dict(tg.group_by("coach_path").len().iter_rows())
    nocoach = tg["coach_id"].null_count()
    pst = paths.get("pst", 0)
    out.append(lines("4. Head coaches, team-games 2019-20 to 2025-26", [
        ("team-games", tg.height), ("  one coach in the season's staff files", paths.get("single", 0)),
        ("  two or more coaches in the files, placed by their technical fouls in the play-by-play", tg.height - paths.get("single", 0) - pst - nocoach),
        ("  by dated hirings and firings (coach_fill.csv)", pst), ("  unknown", nocoach)]))
    rows, ldiag = l2.build(inp)
    reports = ldiag["console"]
    allrows = rows.filter(pl.col("season").is_in(built["team_games"]["season"].unique().implode()))
    cand, _ = l2.challengeable(allrows)
    ch = op.with_kind(after).filter(pl.col("game_id").is_in(allrows["game_id"].unique().implode())).select("game_id", "season", "period", "sec", "team", "won", "kind", "initial_call")
    tr, _, _, diag = op.build(inp, after, built["team_games"], rows)
    if not tr.equals(built["trials"]):
        raise d.DataError("the trials differ from the built ones")
    out.append(lines("5. Last Two Minute reports, 2019-20 to 2026-27", [
        ("reports read", reports["games"] + len(reports["pdf_games"])), ("  of which PDF files", len(reports["pdf_games"])), ("rows", reports["rows"]),
        ("  removed: not regular season", rows.height - reports["rows"]),
        ("  committing team from the play-by-play, another than the comment's", ldiag["team_from_play_by_play_differs"]),
        ("  committing team by hand, out-of-bounds calls that went against the team not listed (out_of_bounds_teams.csv)", ldiag["team_by_hand"]), *call_steps(allrows)]))
    out.append(lines("6. From the challengeable calls to the calls in the last two minutes", trial_steps(cand, ch, diag)))
    main = op.sample(tr, d.MAIN_SEASONS, timeout=True)
    out.append(lines("7. Main sample", sample_steps(tr) + source_steps(main, after)))
    dec = decisions(before, adj)
    main = main.filter(pl.col("challenged")).select("game_id", "period", pl.col("clock_sec").alias("sec")).unique()
    now = dec.with_columns(pl.when(pl.col("field") == "period").then(pl.col("new").cast(pl.Int64, strict=False)).otherwise("period").alias("period"))
    dec = dec.with_columns(now.join(main.with_columns(pl.lit("yes").alias("m")), on=["game_id", "period", "sec"], how="left", maintain_order="left")["m"].fill_null("no").alias("in the main sample"))
    out.append(table(f"8. challenger_adjudicated.csv, {dec.height} lines", dec))
    fix = c.log_team_fixes().select("date", "period", "sec", pl.concat_str("away", "home", separator=", ").alias("old (away, home)"),
                                    pl.concat_str("away_to", "home_to", "challenger_to", separator=", ").alias("new (away, home, challenger)"), "reason")
    out.append(table(f"9. compilation_opponents.csv, {fix.height} lines", fix))
    with without_unreversible():
        full = op.build(inp, after, built["team_games"], rows)[0]
    un = unreversible_status(op.unreversible(), full)
    out.append(table(f"10. unreversible_misses.csv, {un.height} lines", un))
    fc = fill_counts(tg, fill)
    out.append(table(f"11. coach_fill.csv, {fc.height} spans", fc))
    return "\n\n".join(out) + "\n"


def main(argv: list[str]) -> None:
    if len(argv) not in (2, 3):
        raise SystemExit(__doc__)
    text = audit(d.inputs(Path(argv[0]), Path(argv[1])))
    print(text, end="")
    if len(argv) == 3:
        Path(argv[2]).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
