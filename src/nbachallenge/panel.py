"""The coach-game panel. Polars.

One row per head coach and team-game: challenges and failures in the game; the outcome of the coach's last challenge
in an earlier game of the season (prev_won) and of his next challenge in a later game (lead_won, the placebo); games
since the previous challenge; failures and successes 1 to 5 games back; challenges taken since 2019-20 before the game
(exp_n); the opponent's outcome in the game of his previous challenge (opp_prev_fail: any failure;
opp_prev_last_fail: the opponent's last challenge there failed; null when the opponent did not challenge);
week of the season. Games are ordered by date, then by the team's game number. Game ids do not run in date order,
so in a coach-season with a game without a date (2026-27, where the game logs end
and only the challenge log and the L2M reports date games) every column built from the order of games is null.
"""

import polars as pl

BY = ["coach_id", "season"]
ORDERED = ["prev_won", "prev_gid", "prev_gi", "lead_won", "gap", "exp_n", *[f"fail_{k}" for k in range(1, 6)], *[f"succ_{k}" for k in range(1, 6)]]


def coach_games(ch: pl.DataFrame, tg: pl.DataFrame) -> pl.DataFrame:
    """ch: challenges with game_id, team, period, sec, won; tg: team-games with game_id, team, coach_id, season, date, seq."""
    cg = (ch.join(tg.select("game_id", "team", "coach_id"), on=["game_id", "team"], how="inner")
          .sort("coach_id", "game_id", "period", pl.col("sec"), descending=[False, False, False, True], maintain_order=True)
          .group_by("coach_id", "game_id").agg(pl.len().alias("n"), (~pl.col("won")).sum().alias("n_fail"),
                                                pl.col("won").last().alias("last_won"), pl.col("won").first().alias("first_won")))
    pn = (tg.filter(pl.col("coach_id").is_not_null()).join(cg, on=["coach_id", "game_id"], how="left")
          .with_columns(pl.col("n", "n_fail").fill_null(0))
          .sort("coach_id", "season", "date", "seq", nulls_last=True).with_columns(pl.int_range(pl.len()).over(BY).alias("gi")))
    has = pl.col("n") > 0
    pn = pn.with_columns(
        pl.when(has).then(pl.col("last_won")).shift(1).forward_fill().over(BY).alias("prev_won"),
        pl.when(has).then(pl.col("game_id")).shift(1).forward_fill().over(BY).alias("prev_gid"),
        pl.when(has).then(pl.col("gi")).shift(1).forward_fill().over(BY).alias("prev_gi"),
        pl.when(has).then(pl.col("first_won")).shift(-1).backward_fill().over(BY).alias("lead_won"),
        *[(pl.col("n_fail") > 0).cast(pl.Int64).shift(k).over(BY).alias(f"fail_{k}") for k in range(1, 6)],
        *[(has & (pl.col("n_fail") == 0)).cast(pl.Int64).shift(k).over(BY).alias(f"succ_{k}") for k in range(1, 6)],
    ).with_columns((pl.col("gi") - pl.col("prev_gi")).alias("gap"))
    pn = pn.with_columns(pl.col("n").cum_sum().shift(1).over("coach_id", order_by=["season", "date", "seq"]).fill_null(0).alias("exp_n"))
    undated = pl.col("date").is_null().any().over(BY)
    pn = pn.with_columns(*[pl.when(undated).then(None).otherwise(pl.col(c)).alias(c) for c in ORDERED], (~undated).alias("order_known"))
    opp = (tg.join(tg.select("game_id", pl.col("team").alias("opp")), on="game_id").filter(pl.col("team") != pl.col("opp"))
           .select(pl.col("game_id").alias("prev_gid"), pl.col("team").alias("prev_team"), "opp"))
    oo = (ch.sort(["game_id", "period", "sec"], descending=[False, False, True], maintain_order=True).group_by("game_id", "team")
          .agg((~pl.col("won")).any().cast(pl.Int64).alias("opp_prev_fail"), (~pl.col("won").last()).cast(pl.Int64).alias("opp_prev_last_fail")))
    prev_team = tg.filter(pl.col("coach_id").is_not_null()).select(pl.col("game_id").alias("prev_gid"), "coach_id", pl.col("team").alias("prev_team"))
    return (pn.join(prev_team, on=["prev_gid", "coach_id"], how="left").join(opp, on=["prev_gid", "prev_team"], how="left")
            .join(oo.rename({"game_id": "prev_gid", "team": "opp"}), on=["prev_gid", "opp"], how="left")
            .sort("coach_id", "season", "date", "seq", nulls_last=True))


def with_week(pn: pl.DataFrame) -> pl.DataFrame:
    """week: whole weeks since the season's first game date."""
    return pn.with_columns(((pl.col("date") - pl.col("date").min().over("season")).dt.total_days() // 7).alias("week"))


def later_previous(pn: pl.DataFrame) -> pl.DataFrame:
    """Rows whose prev_gid is not a game of the same coach and season dated before the row's game (empty when the
    order of games holds)."""
    prev = pn.select("coach_id", "season", pl.col("game_id").alias("prev_gid"), pl.col("date").alias("prev_date"))
    x = pn.filter(pl.col("prev_gid").is_not_null()).join(prev, on=["coach_id", "season", "prev_gid"], how="left")
    return x.filter(~(pl.col("prev_date") < pl.col("date")).fill_null(False))
