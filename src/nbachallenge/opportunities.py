"""Challenge opportunities (trials) in the L2M window, with their covariates. Polars.

A trial is a challengeable call against a team in the last two minutes of the fourth quarter or in overtime of a game
with an L2M report (l2m.challengeable), or a challenge the team made in that window:
- unchallenged: the L2M row is neither within 1.5 s of any challenge's clock nor cites a coach's challenge; signal = the
  call was graded incorrect (IC);
- challenged: the challenge itself; signal = it succeeded. Its kind is the log's call type, else the play-by-play's
  (foul or oob; other kinds are kept with kind "other"); kind_l2m is the kind of the first challengeable L2M row at its
  clock. Out-of-bounds challenges before 2021-22 are dropped (the same gate as for calls).
Eligibility: ch_left = no earlier challenge by the team in the game, or (from 2023-24) one earlier challenge that
succeeded; to_left = timeouts left at the call from the play-by-play's timeout rows (7 a game, at most 4 in the 4th
and 2 after the later of its 3:00 and its second timeout, 2 per overtime; a successful first challenge's timeout is
returned unless it was mandatory, and a challenged call's own timeout is left out). An unchallenged foul needs a foul by
the team in the play-by-play within 3 s. Every trial carries the covariates the analyses use: the coach and his previous and next outcomes
(panel.coach_games), margin and seconds left, penalty, busy sequence, last 30 seconds, trailing, opponent outcomes.
"""

from pathlib import Path

import polars as pl

from nbachallenge import data as d
from nbachallenge import l2m as l2
from nbachallenge import panel

ERA2 = "2023-24"  # a successful first challenge earns a second
TOL = 1.5  # seconds, L2M clock against challenge clock
BEFORE = 0.15  # seconds: a timeout this much earlier than the call came before it; at the call's clock it follows the whistle
TEAM_FOUL_TYPES = ["Personal", "Shooting", "Loose Ball", "Personal Take", "Transition Take", "Away From Play", "Clear Path"]  # offensive fouls left out
PANEL_COLS = ["prev_won", "order_known", "lead_won", "gap", "exp_n", "opp_prev_fail", *[f"fail_{k}" for k in range(1, 6)], *[f"succ_{k}" for k in range(1, 6)]]


def in_window(period: str = "period", sec: str = "sec") -> pl.Expr:
    return (pl.col(period) >= 4) & (pl.col(sec) <= 120 + TOL)  # L2M reports grade only the last two minutes of an overtime too


def with_kind(ch: pl.DataFrame) -> pl.DataFrame:
    """Challenges with a known challenger: team and kind (the log's type if foul or oob, else the play-by-play's, else other)."""
    k = (pl.when(pl.col("ctype").is_in(["foul", "oob"])).then(pl.col("ctype"))
         .when(pl.col("ctype_pbp").is_in(["foul", "oob"])).then(pl.col("ctype_pbp")).otherwise(pl.lit("other")))
    return ch.filter(pl.col("challenger").is_not_null()).with_columns(k.alias("kind"), pl.col("challenger").alias("team"))


def near_rows(cand: pl.DataFrame, c: pl.DataFrame) -> pl.DataFrame:
    """The L2M row of each challenged play: of the challengeable rows within 1.5 s of the challenge in the same game and
    period, one that cites a challenge if there is one; else, after a failed challenge, the challenger's row of the same
    kind (the call stands), and after a successful one a row of either team graded correct (the report grades the
    corrected call); the closest in time. Other rows near a challenge are separate calls. cand: with challenge (cites
    one); c: with kind (any, if not foul or oob). Returns rid (row number in cand), game_id, period, csec, cteam, won,
    team, rating, difficulty, kind, call_type."""
    x = (cand.with_row_index("rid").join(c.with_row_index("_c").select("_c", "game_id", "period", pl.col("sec").alias("csec"), pl.col("team").alias("cteam"), "won", pl.col("kind").alias("_ck")),
                                         on=["game_id", "period"], how="inner")
         .with_columns((pl.col("clock_sec") - pl.col("csec")).abs().alias("_d")).filter(pl.col("_d") <= TOL))
    same = (pl.col("team") == pl.col("cteam")) & ((pl.col("kind") == pl.col("_ck")) | ~pl.col("_ck").is_in(["foul", "oob"])).fill_null(True)
    ok = pl.col("challenge") | pl.when(pl.col("won")).then(pl.col("rating") == "CC").otherwise(same).fill_null(False)
    # a citing row of the challenger's own team first, then any citing row, then the closest
    return (x.filter(ok).with_columns((pl.col("challenge") & (pl.col("team") == pl.col("cteam"))).fill_null(False).alias("_own"))
            .sort("_c", pl.col("challenge").not_(), pl.col("_own").not_(), "_d", "rid").unique("_c", keep="first", maintain_order=True)
            .select("rid", "game_id", "period", "csec", "cteam", "won", "team", "rating", "difficulty", "kind", "call_type").sort("rid", "csec"))


def grade_agreement(cand: pl.DataFrame, c: pl.DataFrame) -> pl.DataFrame:
    """Check 21: each window challenge with the L2M grade of the challenged play's row (near_rows), if it is the
    challenger's (null if none), and whether the grade agrees with the ruling (IC = won). L2M is published after the
    replay, so agreement measures the gap between the two truths, not an independent validation."""
    first = (near_rows(cand, c).filter(pl.col("team") == pl.col("cteam")).sort("rid").group_by("game_id", "period", "csec", "cteam", maintain_order=True)
             .agg(pl.col("rating").first()))
    cw = c.filter(in_window()).select("game_id", "period", pl.col("sec").alias("csec"), pl.col("team").alias("cteam"), "won")
    return (cw.join(first, on=["game_id", "period", "csec", "cteam"], how="left", maintain_order="left")
            .with_columns(pl.when(pl.col("rating").is_null()).then(None).otherwise((pl.col("rating") == "IC") == pl.col("won")).alias("agree")))


def agreement_summary(g: pl.DataFrame) -> pl.DataFrame:
    """By ruling: challenges, how many have the challenger's L2M row, and the share of those whose grade agrees."""
    return (g.group_by("won").agg(pl.len().alias("n"), pl.col("rating").is_not_null().sum().alias("with_row"), pl.col("agree").mean().alias("agree"))
            .with_columns((pl.col("with_row") / pl.col("n")).alias("share_with_row")).select("won", "n", "with_row", "share_with_row", "agree")
            .with_columns(pl.col("n", "with_row").cast(pl.Int64)))


W_START = 4 * 1000 - 120  # game key (period * 1000 - seconds left) of the 4th's 2:00


def qualification(scores: pl.DataFrame, ch: pl.DataFrame, close: int = 3) -> pl.DataFrame:
    """Check 20: per game, whether it qualifies for an L2M report (a lead of `close` points or fewer at any point in
    the last two minutes of the 4th or in overtime: the league's criterion from 2017-18), and whether that may have
    depended on a successful window challenge: a success in the window at or before the first close moment, or a
    success in a game that never became close. scores: game_id, period, sec, sh, sa (any time); ch: game_id, period,
    sec, won."""
    k = (pl.col("period") * 1000 - pl.col("sec"))
    s = scores.with_columns(k.alias("key"), (pl.col("sh") - pl.col("sa")).abs().alias("gap"))
    entering = (s.filter(pl.col("key") <= W_START).sort("key").group_by("game_id").agg(pl.col("gap").last())
                .filter(pl.col("gap") <= close).select("game_id", pl.lit(float(W_START)).alias("first_close")))
    inside = (s.filter((pl.col("key") > W_START) & (pl.col("gap") <= close)).group_by("game_id")
              .agg(pl.col("key").min().cast(pl.Float64).alias("first_close")))
    first_close = pl.concat([entering, inside]).group_by("game_id").agg(pl.col("first_close").min())
    succ = (ch.filter(in_window() & pl.col("won")).with_columns(k.alias("key")).group_by("game_id")
            .agg(pl.col("key").min().cast(pl.Float64).alias("first_success")))
    return (s.select("game_id").unique().join(first_close, on="game_id", how="left").join(succ, on="game_id", how="left")
            .with_columns(pl.col("first_close").is_not_null().alias("qualifies"), pl.col("first_success").is_not_null().alias("success_in_window"))
            .with_columns((pl.col("success_in_window") & (pl.col("first_close").is_null() | (pl.col("first_close") >= pl.col("first_success"))))
                          .alias("may_depend")))


def after_ejection(tr: pl.DataFrame, ej: pl.DataFrame) -> pl.Series:
    """Check 26: whether each trial comes after its team's head coach (the trial's coach_id) was ejected in that game,
    so that an assistant decided. tr: game_id, team, period, clock_sec, coach_id; ej: game_id, period, sec, person_id
    (the play-by-play's ejection rows). Returned in tr's row order."""
    e = (ej.select("game_id", pl.col("person_id").cast(pl.Int64).alias("coach_id"), (pl.col("period") * 1000 - pl.col("sec")).alias("ek"))
         .group_by("game_id", "coach_id").agg(pl.col("ek").min()))
    x = (tr.with_row_index("_r").with_columns(pl.col("coach_id").cast(pl.Int64), (pl.col("period") * 1000 - pl.col("clock_sec")).alias("_k"))
         .join(e, on=["game_id", "coach_id"], how="left").sort("_r"))
    return (x["ek"].is_not_null() & (x["_k"] > x["ek"])).rename("after_ejection")


def unchallenged(cand: pl.DataFrame, near: pl.DataFrame) -> pl.DataFrame:
    """Unchallenged trials: challengeable rows that are not a challenged play (near) and do not cite a challenge."""
    return (cand.with_row_index("rid").filter(~pl.col("rid").is_in(near["rid"].implode()) & ~pl.col("challenge")).drop("rid")
            .with_columns(pl.lit(False).alias("challenged"), (pl.col("rating") == "IC").alias("signal")))


UNREVERSIBLE = Path(__file__).with_name("unreversible_misses.csv")


def unreversible() -> pl.DataFrame:
    """Graded-incorrect fouls whose correct call is worse for the charged team (a shooting foul or continuation should
    have been awarded), hand-coded from the L2M comments of the unchallenged incorrect calls of the lead sample."""
    return pl.read_csv(UNREVERSIBLE, schema_overrides={"game_id": pl.String, "period": pl.Int64, "clock_sec": pl.Float64})


def drop_unreversible(un: pl.DataFrame) -> pl.DataFrame:
    """Unchallenged trials without the calls in unreversible()."""
    keys = ["game_id", "period", "clock_sec", "team", "call_type"]
    rnd = pl.col("clock_sec").round(1)
    return un.with_columns(rnd).join(unreversible().with_columns(rnd).select(keys), on=keys, how="anti", maintain_order="left")


def challenged(c: pl.DataFrame, near: pl.DataFrame) -> pl.DataFrame:
    """The window's challenges as trials (signal = won), with the L2M difficulty, kind and call type of the first
    challenged play's row (near_rows); out-of-bounds challenges before 2021-22 dropped."""
    first = (near.sort("rid").group_by("game_id", "period", "csec", "cteam", maintain_order=True)
             .agg(pl.col("difficulty").first(), pl.col("kind").first().alias("kind_l2m"), pl.col("call_type").first())
             .rename({"csec": "clock_sec", "cteam": "team"}))
    cw = (c.filter(in_window()).with_columns(pl.col("won").alias("signal"), pl.lit(True).alias("challenged"), pl.col("sec").alias("clock_sec"),
                                              pl.when(pl.col("won")).then(pl.lit("hit")).otherwise(pl.lit("fa")).alias("rating"))
          .filter(~((pl.col("kind") == "oob") & (pl.col("season") < l2.OOB_FROM))))
    return cw.join(first, on=["game_id", "period", "clock_sec", "team"], how="left", maintain_order="left")


def subtype(call_type: pl.Expr) -> pl.Expr:
    """Call subtype for check 2's item effects: shooting, personal, loose_ball, offensive, out_of_bounds, other_foul,
    unknown (a challenged play without a challengeable L2M row at its clock)."""
    c = call_type.fill_null("")
    return (pl.when(c == "").then(pl.lit("unknown")).when(c == "Foul: Shooting").then(pl.lit("shooting"))
            .when(c == "Foul: Personal").then(pl.lit("personal")).when(c == "Foul: Loose Ball").then(pl.lit("loose_ball"))
            .when(c.str.starts_with("Foul: Offensive")).then(pl.lit("offensive")).when(c.str.starts_with("Foul:")).then(pl.lit("other_foul"))
            .otherwise(pl.lit("out_of_bounds")))


def coarse_subtype() -> pl.Expr:
    """Check 2's call subtype, defined alike for every trial without the outcome leaking in: defensive (shooting,
    personal and other fouls), offensive, loose_ball, out_of_bounds. A challenged play takes the challenge log's initial
    call, recorded before the review (the L2M row at a challenge's clock depends on the outcome: overturned calls often
    leave no row, or the reassigned call's); without one, its kind. An unchallenged call takes its L2M call type."""
    ic = pl.col("initial_call").fill_null("").str.to_lowercase()
    from_log = (pl.when(ic.str.contains("offensive|charge")).then(pl.lit("offensive")).when(ic.str.contains("loose ball")).then(pl.lit("loose_ball"))
                .when(ic.str.contains("possession|oob|out of bounds")).then(pl.lit("out_of_bounds"))
                .when(pl.col("kind") == "foul").then(pl.lit("defensive")).otherwise(pl.lit("out_of_bounds")))
    s = subtype(pl.col("call_type"))
    from_l2m = pl.when(s.is_in(["shooting", "personal", "other_foul"])).then(pl.lit("defensive")).otherwise(s)
    return pl.when(pl.col("challenged")).then(from_log).otherwise(from_l2m).alias("subtype")


def availability(tr: pl.DataFrame, c: pl.DataFrame) -> pl.DataFrame:
    """n_prior, won_prior (the team's challenges in the game before the trial's clock) and ch_left (a challenge made is
    eligible whatever the count: 3 challenges in 2024-25 and 2025-26 follow counts that leave none)."""
    before = (pl.col("cp_") < pl.col("period")) | ((pl.col("cp_") == pl.col("period")) & (pl.col("cs") > pl.col("clock_sec")))
    prior = (tr.select("tid", "game_id", "team", "period", "clock_sec")
             .join(c.select("game_id", "team", pl.col("period").alias("cp_"), pl.col("sec").alias("cs"), "won"), on=["game_id", "team"], how="inner")
             .filter(before).group_by("tid").agg(pl.len().alias("n_prior"), pl.col("won").sum().alias("won_prior")))
    out = tr.join(prior, on="tid", how="left").with_columns(pl.col("n_prior", "won_prior").fill_null(0).cast(pl.Int64))
    held = (pl.col("n_prior") == 0) | ((pl.col("season") >= ERA2) & (pl.col("n_prior") == 1) & (pl.col("won_prior") == 1))
    return out.with_columns((pl.col("challenged") | held).alias("ch_left"))


def timeout_rows(p: pl.LazyFrame, teams: pl.DataFrame, games: list[str]) -> pl.DataFrame:
    """game_id, team, period, sec of the play-by-play's timeout rows (the rows carry only home or away)."""
    t = (p.filter(pl.col("game_id").is_in(games) & (pl.col("action_type") == "Timeout") & pl.col("location").is_in(["h", "v"]))
         .select("game_id", "order_index", "period", "location", "sec").collect())
    t = t.join(teams.select("game_id", "home", "away"), on="game_id", how="left")
    return t.select("game_id", pl.when(pl.col("location") == "h").then(pl.col("home")).otherwise(pl.col("away")).alias("team"), "period", "sec")


def timeout_index(to: pl.DataFrame) -> pl.DataFrame:
    """to with k, the timeout's place among all the timeouts of its game and period, either team's (0 the first), by the
    clock. A period's first two timeouts are its mandatory ones (Rule 5, Section VI(c)); overtime has none."""
    return (to.with_row_index("_r").sort("game_id", "period", pl.col("sec").neg(), "_r")
            .with_columns(pl.int_range(pl.len()).over("game_id", "period").alias("k")).sort("_r").drop("_r"))


def refunded(to: pl.DataFrame, c: pl.DataFrame) -> pl.DataFrame:
    """to with refunded: the timeout of the team's successful first challenge of the game, returned unless it was one of
    the period's two mandatory timeouts (Rule 14, Section V(b)). The challenge's timeout is the team's nearest to its
    clock within TOL. c: every challenge, game_id, team, period, sec, won."""
    first = (c.filter(pl.col("team").is_not_null() & pl.col("sec").is_not_null()).sort("game_id", "team", "period", pl.col("sec").neg())
             .unique(["game_id", "team"], keep="first", maintain_order=True).filter(pl.col("won"))
             .select("game_id", "team", "period", pl.col("sec").alias("cs")))
    x = timeout_index(to).with_row_index("_i")
    hit = (x.join(first, on=["game_id", "team", "period"], how="inner").with_columns((pl.col("sec") - pl.col("cs")).abs().alias("dt"))
           .filter(pl.col("dt") <= TOL).sort("game_id", "team", "dt", "_i").unique(["game_id", "team"], keep="first")
           .filter((pl.col("period") >= 5) | (pl.col("k") >= 2)))
    return x.with_columns(pl.col("_i").is_in(hit["_i"].implode()).alias("refunded")).drop("_i", "k")


def timeouts_left(tr: pl.DataFrame, to: pl.DataFrame) -> pl.DataFrame:
    """to_left at the trial's clock. Every timeout of the team in earlier periods counts as used, and in the trial's
    period every one whose clock is more than BEFORE (0.15 s) earlier than the call's. Timeouts at the call's
    clock follow the whistle: in the window, 672 of the unchallenged calls' and 590 of the challenged calls' timeouts
    within 3 s sit within 0.05 s of it. A challenged trial leaves out the
    one timeout that initiated the challenge if the play-by-play's clock puts it earlier: the counted timeout nearest
    the call within 1.5 s. Refunded timeouts (refunded) are not used. The 4th's limit of two applies to timeouts after
    the later of 3:00 and the period's second timeout, its second mandatory one (Rule 5, Section VI(a)). tr
    without `challenged` counts as unchallenged; to: game_id, team, period, sec, and refunded if known."""
    ch = pl.col("challenged") if "challenged" in tr.columns else pl.lit(False)
    t = (tr.select("tid", "game_id", "team", "period", "clock_sec", ch.alias("challenged"))
         .join(timeout_index(to).with_row_index("toid").rename({"period": "tp", "sec": "ts"}), on=["game_id", "team"], how="inner"))
    if "refunded" in to.columns:
        t = t.filter(~pl.col("refunded"))
    t = t.filter((pl.col("tp") < pl.col("period")) | ((pl.col("tp") == pl.col("period")) & (pl.col("ts") > pl.col("clock_sec") + BEFORE)))
    own = (t.filter(pl.col("challenged") & (pl.col("tp") == pl.col("period")) & ((pl.col("ts") - pl.col("clock_sec")).abs() <= TOL))
           .with_columns((pl.col("ts") - pl.col("clock_sec")).abs().alias("dt")).sort("tid", "dt", "toid").unique("tid", keep="first"))
    t = t.join(own.select("tid", "toid"), on=["tid", "toid"], how="anti")
    agg = t.group_by("tid").agg((pl.col("tp") <= 4).sum().alias("u_reg"), (pl.col("tp") == 4).sum().alias("u_q4"),
                                ((pl.col("tp") == 4) & (pl.col("ts") <= 180) & (pl.col("k") >= 2)).sum().alias("u_q4_3"), (pl.col("tp") == pl.col("period")).sum().alias("u_this"))
    out = tr.join(agg, on="tid", how="left").with_columns(pl.col("u_reg", "u_q4", "u_q4_3", "u_this").fill_null(0).cast(pl.Int64))
    return out.with_columns(
        pl.when(pl.col("period") <= 4).then(pl.min_horizontal(7 - pl.col("u_reg"), 4 - pl.col("u_q4"), 2 - pl.col("u_q4_3")))
        .otherwise(2 - pl.col("u_this")).alias("to_left")).drop("u_reg", "u_q4", "u_q4_3", "u_this")


def score_keys(s: pl.DataFrame) -> pl.DataFrame:
    """Score rows (game_id, order_index, period, sec, sh, sa; scores filled forward in play order) keyed by
    period * 1000 - sec + order_index * 1e-7 for an as-of join."""
    s = (s.sort("game_id", "order_index").with_columns(pl.col("sh").forward_fill().over("game_id").fill_null(0),
                                                        pl.col("sa").forward_fill().over("game_id").fill_null(0)))
    return s.select("game_id", (pl.col("period") * 1000 - pl.col("sec") + pl.col("order_index") * 1e-7).alias("key"), "sh", "sa").sort("key")


def final_scores(s: pl.DataFrame, x: pl.DataFrame) -> pl.DataFrame:
    """Per game: final scores (filled forward in play order), possessions (the largest possession number), and free
    throws in the L2M window (made: the description does not start with MISS; the rows carry no shot result).
    s: game_id, order_index, sh, sa; x: game_id, is_free_throw, period, sec, description, poss."""
    f = (s.sort("game_id", "order_index").with_columns(pl.col("sh").forward_fill().over("game_id").fill_null(0),
                                                        pl.col("sa").forward_fill().over("game_id").fill_null(0))
         .group_by("game_id").agg(pl.col("sh").last(), pl.col("sa").last()))
    ft = x.filter(pl.col("is_free_throw").fill_null(False) & ((pl.col("period") >= 5) | ((pl.col("period") == 4) & (pl.col("sec") <= 120))))
    ft = ft.group_by("game_id").agg((~pl.col("description").fill_null("").str.starts_with("MISS")).sum().alias("ft_made"), pl.len().alias("ft_att"))
    poss = x.group_by("game_id").agg(pl.col("poss").max())
    return f.join(poss, on="game_id", how="left").join(ft, on="game_id", how="left").with_columns(pl.col("ft_made", "ft_att").fill_null(0))


def margin_at(tr: pl.DataFrame, sc: pl.DataFrame, teams: pl.DataFrame) -> pl.DataFrame:
    """The team's margin just before the trial's clock."""
    x = tr.with_row_index("_r").with_columns((pl.col("period") * 1000 - pl.col("clock_sec") - 0.05).alias("key")).sort("key")
    x = x.join_asof(sc, on="key", by="game_id", strategy="backward", check_sortedness=False).join(teams.select("game_id", "home", "away"), on="game_id", how="left")
    x = x.with_columns(pl.when(pl.col("team") == pl.col("home")).then(pl.col("sh") - pl.col("sa"))
                       .when(pl.col("team") == pl.col("away")).then(pl.col("sa") - pl.col("sh")).alias("margin"))
    return x.sort("_r").drop("_r", "key", "sh", "sa", "home", "away")


def conditions(tr: pl.DataFrame, ev: pl.DataFrame) -> pl.DataFrame:
    """Conditions before the call: busy = events in the 10 game seconds before it; tf_before, tf_last2 =
    the team's fouls before it in the period (and in its last two minutes); pen = the team is in the penalty (its 5th
    team foul of a quarter, 4th of an overtime, or 2nd in the last two minutes); pen_foul, busy2 (2 or more events),
    last30, behind. ev: game_id, period, es (seconds left), eteam, is_foul, sub_type of non-administrative events."""
    t = tr.select("tid", "game_id", "period", "clock_sec", "team").join(ev, on=["game_id", "period"], how="inner")
    before = pl.col("es") > pl.col("clock_sec") + 0.5
    tfoul = pl.col("is_foul").fill_null(False) & pl.col("sub_type").is_in(TEAM_FOUL_TYPES) & (pl.col("eteam") == pl.col("team"))
    feat = t.group_by("tid").agg((before & (pl.col("es") <= pl.col("clock_sec") + 10)).sum().alias("busy"), (before & tfoul).sum().alias("tf_before"),
                                 (before & tfoul & (pl.col("es") <= 120)).sum().alias("tf_last2"))
    out = tr.join(feat, on="tid", how="left").with_columns(pl.col("busy", "tf_before", "tf_last2").fill_null(0).cast(pl.Int64))
    pen = ((pl.col("period") <= 4) & (pl.col("tf_before") >= 4)) | ((pl.col("period") >= 5) & (pl.col("tf_before") >= 3)) | (pl.col("tf_last2") >= 1)
    return out.with_columns(pen.cast(pl.Int64).alias("pen")).with_columns(
        (pl.col("pen") * (pl.col("kind") == "foul").cast(pl.Int64)).alias("pen_foul"), (pl.col("busy") >= 2).cast(pl.Int64).alias("busy2"),
        (pl.col("clock_sec") <= 30).cast(pl.Int64).alias("last30"), (pl.col("margin") < 0).cast(pl.Int64).alias("behind"))


CALL_GAP = 3.0  # seconds: the report's clock against the play-by-play row of the foul


def called_on_team(tr: pl.DataFrame, ev: pl.DataFrame) -> pl.DataFrame:
    """tr without the unchallenged fouls that the play-by-play does not charge to the team within CALL_GAP seconds: the
    report names a player who was not the one called, or a play without a whistle. ev: as in conditions."""
    f = ev.filter(pl.col("is_foul").fill_null(False)).select("game_id", "period", "es", pl.col("eteam").alias("team"))
    own = (tr.select("tid", "game_id", "period", "team", "clock_sec").join(f, on=["game_id", "period", "team"], how="inner")
           .filter((pl.col("es") - pl.col("clock_sec")).abs() <= CALL_GAP)["tid"].unique())
    return tr.filter(pl.col("challenged") | (pl.col("kind") != "foul") | pl.col("tid").is_in(own.implode()))


def opponent_now(tr: pl.DataFrame, c: pl.DataFrame) -> pl.DataFrame:
    """opp_fail_now, opp_won_now: the opponent failed (won) a challenge earlier in the same game."""
    oc = c.select("game_id", pl.col("team").alias("oteam"), pl.col("period").alias("op"), pl.col("sec").alias("os"), "won")
    now = (tr.select("tid", "game_id", "team", "period", "clock_sec").join(oc, on="game_id").filter(pl.col("oteam") != pl.col("team"))
           .filter((pl.col("op") < pl.col("period")) | ((pl.col("op") == pl.col("period")) & (pl.col("os") > pl.col("clock_sec") + TOL)))
           .group_by("tid").agg((~pl.col("won")).any().cast(pl.Int64).alias("opp_fail_now"), pl.col("won").any().cast(pl.Int64).alias("opp_won_now")))
    return tr.join(now, on="tid", how="left").with_columns(pl.col("opp_fail_now", "opp_won_now").fill_null(0))


TRIAL_COLS = ["tid", "game_id", "season", "period", "clock_sec", "team", "kind", "kind_l2m", "call_type", "initial_call", "signal", "challenged", "rating",
              "difficulty", "n_prior", "won_prior", "ch_left", "to_left"]


def home_side(tr: pl.DataFrame, teams: pl.DataFrame) -> pl.DataFrame:
    """tr with at_home: 1 where the opportunity's team plays at home, else 0. teams: game_id, home."""
    out = tr.join(teams.select("game_id", "home"), on="game_id", how="left", maintain_order="left")
    return out.with_columns((pl.col("team") == pl.col("home")).cast(pl.Int64).alias("at_home")).drop("home")


def previous_outcome() -> pl.Expr:
    """prev: the outcome of the coach's last challenge in an earlier game (success, fail, or none before the first);
    null where the coach-season's order of games is unknown (order_known False: an undated game, 2026-27)."""
    return (pl.when(pl.col("order_known").eq(False)).then(None).when(pl.col("prev_won").is_null()).then(pl.lit("none"))
            .when(pl.col("prev_won")).then(pl.lit("success")).otherwise(pl.lit("fail")).alias("prev"))


def build(inp: d.Inputs, ch: pl.DataFrame, tg: pl.DataFrame, l2m_rows: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    """Trials (every kind, every season, with and without a head coach) with their covariates, the coach-game panel,
    the L2M games' final scores, possessions, window free throws and home margin at the 4th's 2:00 (for the cost), and
    diagnostics. ch, tg: challenges.build; l2m_rows: l2m.build."""
    ch_all = with_kind(ch)
    rows = l2m_rows.filter(pl.col("season").is_in(tg["season"].unique().implode()))
    games = rows["game_id"].unique()
    cand, no_team = l2.challengeable(rows)
    c = ch_all.filter(pl.col("game_id").is_in(games.implode())).select("game_id", "season", "period", "sec", "team", "won", "kind", "initial_call")
    near = near_rows(cand, c)
    un0 = unchallenged(cand, near)
    un = drop_unreversible(un0).with_columns(pl.lit(None, pl.String).alias("kind_l2m"))
    unrev = un0.height - un.height
    cw = challenged(c, near)
    tr = pl.concat([un.select([x for x in TRIAL_COLS if x in un.columns and x != "tid"]),
                    cw.select([x for x in TRIAL_COLS if x in cw.columns and x != "tid"])], how="diagonal_relaxed").with_row_index("tid")
    tr = availability(tr, c)
    diag = {"l2m_challengeable": cand.height, "no_team": no_team, "near_rows": near["rid"].n_unique(),
            "near_grades": dict(cand.with_row_index("rid").filter(pl.col("rid").is_in(near["rid"].implode())).group_by("rating").len().iter_rows()),
            "window_challenges": c.filter(in_window()).height, "unreversible_dropped": unrev, "unreversible_listed": unreversible().height}
    to, sc, ev, teams, fin = [], [], [], [], []
    for s in sorted(rows["season"].unique().to_list()):
        p = d.pbp(inp, s).filter(pl.col("game_id").is_in(games.implode()))
        t = d.pbp_teams(p)
        teams.append(t)
        to.append(timeout_rows(p, t, games.to_list()))
        s_ = p.select("game_id", "order_index", "period", "sec", pl.col("score_home").cast(pl.Int64, strict=False).alias("sh"),
                      pl.col("score_away").cast(pl.Int64, strict=False).alias("sa")).collect()
        sc.append(s_)
        fin.append(final_scores(s_, p.select("game_id", "is_free_throw", "period", "sec", "description",
                                             pl.col("possession_number").cast(pl.Int64, strict=False).alias("poss")).collect()))
        ev.append(p.filter(~pl.col("action_type").is_in(["Substitution", "Timeout", "Instant Replay", ""]))
                  .select("game_id", "period", "location", "sub_type", "is_foul", pl.col("sec").alias("es")).collect()
                  .join(t.select("game_id", "home", "away"), on="game_id", how="left")
                  .with_columns(pl.when(pl.col("location") == "h").then(pl.col("home")).when(pl.col("location") == "v").then(pl.col("away")).alias("eteam"))
                  .drop("home", "away", "location"))
    teams_df = pl.concat(teams)
    tr = timeouts_left(tr, refunded(pl.concat(to), c))
    keys = score_keys(pl.concat(sc))
    tr = home_side(margin_at(tr, keys, teams_df), teams_df)
    games_info = pl.concat(fin).join(teams_df.select("game_id", "home", "away"), on="game_id", how="left")
    m200 = margin_at(games_info.select("game_id", pl.col("home").alias("team"), pl.lit(4).alias("period"), pl.lit(120.0).alias("clock_sec")), keys, teams_df)
    games_info = games_info.join(m200.select("game_id", pl.col("margin").alias("home_margin_200")), on="game_id", how="left").with_columns(d.season_of_gid(pl.col("game_id")))
    n0 = tr.height
    tr = called_on_team(tr, pl.concat(ev))
    diag["fouls_not_on_team_dropped"] = n0 - tr.height
    tr = conditions(tr, pl.concat(ev))
    tr = opponent_now(tr, c)
    pn = panel.with_week(panel.coach_games(ch_all, tg))
    if panel.later_previous(pn).height:  # every previous game must be dated before the row's game
        raise d.DataError(f"previous games not before the game: {panel.later_previous(pn).select('game_id', 'prev_gid').rows()[:5]}")
    tr = tr.join(tg.select("game_id", "team", "coach_id", "coach_path"), on=["game_id", "team"], how="left")
    tr = tr.join(pn.select("game_id", "team", "coach_id", *PANEL_COLS), on=["game_id", "team", "coach_id"], how="left")
    tr = tr.with_columns(previous_outcome(), pl.col("fail_1").alias("fail_prev_game")).sort("tid")
    diag["trials"] = tr.height
    diag["no_coach"] = int(tr["coach_id"].null_count())
    diag["coach_from_pst"] = int((tr["coach_path"] == "pst").sum())
    return tr, pn, games_info, diag


def sample(tr: pl.DataFrame, seasons: list[str], timeout: bool, kinds: tuple[str, ...] = ("foul", "oob"), kind_col: str = "kind_alt") -> pl.DataFrame:
    """Trials of the analyses: a head coach, the seasons given, a challenge left, a timeout left when `timeout`, and a
    known kind. kind_col = "kind_alt" takes the L2M kind where the challenge has none; kind_col = "kind" keeps typed
    challenges only."""
    if kind_col == "kind_alt":
        tr = tr.with_columns(pl.when(pl.col("kind").is_in(list(kinds))).then(pl.col("kind")).otherwise(pl.col("kind_l2m")).alias("kind_alt"))
    out = tr.filter(pl.col("coach_id").is_not_null() & pl.col("season").is_in(seasons) & pl.col("ch_left") & pl.col(kind_col).is_in(list(kinds)))
    if kind_col != "kind":
        out = out.with_columns(pl.col(kind_col).alias("kind"))
    return out.filter(pl.col("to_left") >= 1) if timeout else out
