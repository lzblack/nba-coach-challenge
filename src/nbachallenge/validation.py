"""Coaching quality net of roster strength, against the coaches' signal-detection estimates and challenge frequency.
numpy; polars for the data. Optional: no other section reads its result, and only Table C.2 prints it.

Roster strength of a team-game: 5 x the minutes-weighted mean of its players' net ratings (points per 100
possessions relative to an average player), regularized adjusted plus-minus estimated from the lineup stints of
github.com/ramirobentes/nba_data and read from a CSV file (PLAYER_ID, season, net), whose sha256 the run logs. Lead:
each player's rating of the previous season, so the coach's own season does not enter it;
a player without one (a rookie, or back from a year out) gets the mean rating of such players in the season. Beside it:
the same season's rating (players without one, a few minutes in total, count as average). Coaching quality: the mean
residual of the coach's team-games from margin = a + b (own roster - opponent roster) + c home.
"""

from pathlib import Path

import numpy as np
import polars as pl

from nbachallenge import data as d


def minutes(inp: d.Inputs, seasons: list[str]) -> pl.DataFrame:
    """PLAYER_ID, TEAM_ID, GAME_ID, season, min of every regular-season player-game (NBA.com game logs)."""
    names = [f"P_{s}_Regular.csv" for s in seasons]
    paths = d.verified(inp.gamelogs, inp.pins["gamelogs"], names)
    return (pl.scan_csv(paths, infer_schema=False)
            .select(pl.col("PLAYER_ID").cast(pl.Int64), pl.col("TEAM_ID").cast(pl.Int64), "GAME_ID", d.season_of_gid(pl.col("GAME_ID")),
                    pl.col("MIN").cast(pl.Float64).fill_null(0).alias("min"))
            .collect())


def team_margins(inp: d.Inputs, seasons: list[str]) -> pl.DataFrame:
    """TEAM_ID, GAME_ID, season, margin, home of every regular-season team-game."""
    names = [f"T_{s}_Regular.csv" for s in seasons]
    paths = d.verified(inp.gamelogs, inp.pins["gamelogs"], names)
    return (pl.scan_csv(paths, infer_schema=False)
            .select(pl.col("TEAM_ID").cast(pl.Int64), "GAME_ID", d.season_of_gid(pl.col("GAME_ID")), pl.col("PLUS_MINUS").cast(pl.Float64).alias("margin"),
                    pl.col("MATCHUP").str.contains(" vs. ", literal=True).alias("home"))
            .collect())


def _prev(season: pl.Expr) -> pl.Expr:
    y = season.str.slice(0, 4).cast(pl.Int64) + 1
    return pl.format("{}-{}", y, ((y + 1) % 100).cast(pl.String).str.zfill(2))


def roster_index(mins: pl.DataFrame, rapm: pl.DataFrame, prior: bool) -> pl.DataFrame:
    """GAME_ID, TEAM_ID, roster: 5 x the minutes-weighted mean rating (prior: last season's, newcomers at the season's
    newcomer mean; else this season's, missing as 0)."""
    r = rapm.select(pl.col("PLAYER_ID").cast(pl.Int64), "season", pl.col("net").cast(pl.Float64))
    if prior:
        shifted = r.with_columns(_prev(pl.col("season")).alias("season"))  # last season's rating, keyed by the next season
        new = r.join(shifted.select("PLAYER_ID", "season"), on=["PLAYER_ID", "season"], how="anti")
        newcomer = new.group_by("season").agg(pl.col("net").mean().alias("new_mean"))
        x = (mins.join(shifted, on=["PLAYER_ID", "season"], how="left").join(newcomer, on="season", how="left")
             .with_columns(pl.coalesce("net", "new_mean", pl.lit(0.0)).alias("rating")))
    else:
        x = mins.join(r, on=["PLAYER_ID", "season"], how="left").with_columns(pl.col("net").fill_null(0.0).alias("rating"))
    return (x.group_by("GAME_ID", "TEAM_ID").agg((5 * (pl.col("min") * pl.col("rating")).sum() / pl.col("min").sum()).alias("roster"))
            .sort("GAME_ID", "TEAM_ID"))


def quality(tgm: pl.DataFrame, roster: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Coaching quality per coach (mean residual over his team-games, and games) and the fit (slope on the roster
    difference, home, R2). tgm: GAME_ID, TEAM_ID, margin, home, coach_id, season."""
    x = tgm.join(roster, on=["GAME_ID", "TEAM_ID"], how="inner")
    opp = x.select("GAME_ID", pl.col("TEAM_ID").alias("OPP"), pl.col("roster").alias("opp_roster"))
    x = x.join(opp, on="GAME_ID").filter(pl.col("OPP") != pl.col("TEAM_ID")).with_columns((pl.col("roster") - pl.col("opp_roster")).alias("diff"))
    xm = np.column_stack([np.ones(x.height), x["diff"].to_numpy(), x["home"].cast(pl.Float64).to_numpy()])
    y = x["margin"].to_numpy()
    b, *_ = np.linalg.lstsq(xm, y, rcond=None)
    e = y - xm @ b
    x = x.with_columns(pl.Series("resid", e))
    q = (x.filter(pl.col("coach_id").is_not_null()).group_by("coach_id")
         .agg(pl.col("resid").mean().alias("quality"), pl.len().alias("games")).sort("coach_id"))
    return q, {"slope": float(b[1]), "home": float(b[2]), "r2": float(1 - e @ e / np.sum((y - y.mean()) ** 2)), "team_games": x.height}


def correlations(q: pl.DataFrame, other: pl.DataFrame, cols: list[str], reps: int, rng: np.random.Generator) -> dict:
    """Correlation of coaching quality with each column across coaches, with a bootstrap over coaches."""
    j = q.join(other, on="coach_id", how="inner").sort("coach_id")  # a fixed order: the bootstrap draws rows by position
    out = {}
    for c in cols:
        jc = j.filter(pl.col("quality").is_not_null() & pl.col(c).is_not_null() & pl.col(c).is_not_nan())
        a, b = jc["quality"].to_numpy(), jc[c].to_numpy()
        bs = []
        for _ in range(reps):
            s = rng.integers(0, len(a), len(a))
            bs.append(np.corrcoef(a[s], b[s])[0, 1])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        out[c] = {"coaches": jc.height, "corr": float(np.corrcoef(a, b)[0, 1]), "lo": float(lo), "hi": float(hi)}
    return out


def read_rapm(path: Path) -> tuple[pl.DataFrame, str]:
    """The player ratings (PLAYER_ID, season, net) and the file's sha256 (logged; the file is not pinned)."""
    import hashlib

    return pl.read_csv(path), hashlib.sha256(path.read_bytes()).hexdigest()
