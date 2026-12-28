"""Appendix analyses: which failures are followed by fewer challenges, review labels, instruments. numpy; polars for the data.

Predicted chance: each challenge's success probability from what is known when the coach decides: call type, coarse
initial call, late (last two minutes of the 4th and overtime), period, the challenger's margin before the review
(clipped at 25) and its square with a missing indicator, his timeouts used before the review (clipped at 7), home,
second challenge in the game, season, the coach's own success rate in earlier games of the season shrunk toward the
league's rate (weight 5), and the league's rate on the same call type in the 14 days before (weight 10). The league's
rate is the season's success rate on dates before the review's, seeded with 50 challenges at the previous season's
rate (0.5 in 2019-20), so no feature uses the review's own date or later. A logit, cross-fitted over 5 folds of games,
on the challenges of 2019-20 to 2025-26 whose call type comes from a challenge log (`type_from_log`; play-by-play rows
lose the foul row when the call is overturned, so their type depends on the outcome). The features count every
challenge; the panel tests use the seasons given. The season dummies are fitted on other folds of the same season,
later games included. Margin and timeouts come from the play-by-play: scores forward-filled to the last row before the
review row; timeouts of the challenger's side before it, leaving out those at the review's own clock (the challenge's
timeout). A challenge without a challenger reads as the visitors'.

Panel tests (next-game challenge, coach, season and week effects, clusters coach; rows whose previous challenge came
in the immediately previous game): the previous failure by tercile of the previous challenge's predicted chance (high
minus low), and the expected failure (1 - p) against the surprise (failed - (1 - p)). The previous challenge's p is
that of the challenge whose outcome is prev_won (the last challenge of the coach's latest earlier game with a
challenge); where it has no prediction (a play-by-play call type) the row is dropped.

Review labels: the previous outcome split into success, "Ruling Stands", "Support Ruling" and other (the play-by-play
Instant Replay sub_type of the challenge's review row, the challenge table's `oi`), with the test stands minus support,
all seasons and by era (before and from 2023-24).

Instruments: Z1 Replay Center (the previous challenge was out-of-bounds in 2025-26 or later), Z2 the league's failure
rate on the same call type within one day either side, own game left out, at least 5 other challenges; first stages and
reduced forms with coach, season, week and previous call-type effects, clusters coach; the cluster-robust F of one
instrument is the squared t. No 2SLS: neither instrument is usable.
"""

from datetime import timedelta
from typing import Sequence

import numpy as np
import polars as pl

from nbachallenge import data as d
from nbachallenge import rejection as rj
from nbachallenge import stats

FOLDS = 5
LATE_SEC = 120.0
W_OWN, W_LEAGUE, WINDOW_DAYS = 5, 10, 14
W_CREW = 10  # the crew's rate: each official's earlier challenges shrunk toward the league's rate with this weight
LR_PRIOR_N, LR_FIRST = 50, 0.5  # the league rate's seed: 50 challenges at the previous season's rate (0.5 before 2019-20)
RC_FROM = "2025-26"  # the Replay Center decides the proximate foul on out-of-bounds challenges
ERA2 = rj.ERA2
FE = ["coach_id", "season", "week"]
CATS = ["ct", "call", "per", "season"]
NUMS = ["late", "mg", "mg2", "mg_na", "tou", "home_ch", "second", "own_rate", "v_rate"]
EXTRA_NUMS = ["crew_rate", "ft", "ft_trouble"]
LINEUP = [f"{s}_player_{i}" for s in ("off", "def") for i in range(1, 6)]
FT_GAP = 2.0  # seconds: fouls this close to the review's clock may be the challenged call, whose row an overturn removes
PBP_NEEDED = ["game_id", "order_index", "period", "sec", "location", "action_type", "sub_type", "score_home", "score_away"]


def call_type() -> pl.Expr:
    """The log's call type if foul, oob or gt_bi, else the play-by-play's, else unknown."""
    keep = ["foul", "oob", "gt_bi"]
    return (pl.when(pl.col("ctype").is_in(keep)).then(pl.col("ctype")).when(pl.col("ctype_pbp").is_in(keep)).then(pl.col("ctype_pbp"))
            .otherwise(pl.lit("unknown")))


def late() -> pl.Expr:
    return ((pl.col("period") == 4) & (pl.col("sec") <= LATE_SEC)) | (pl.col("period") >= 5)


# the play-by-play context of a review

def review_context(p: pl.DataFrame, ch: pl.DataFrame) -> pl.DataFrame:
    """game_id, oi, margin (the challenger's, before the review row), to_used (his side's timeouts before it, not at the
    review's clock), label (the review row's sub_type when it is an Instant Replay row). p: play-by-play rows of the
    games; ch: challenges with game_id, oi, challenger, home."""
    p = (p.select("game_id", "order_index", "period", "sec", "location", "action_type", "sub_type",
                  pl.col("score_home").cast(pl.Int64, strict=False).alias("sh"), pl.col("score_away").cast(pl.Int64, strict=False).alias("sa"))
         .sort("game_id", "order_index").with_columns(pl.col("sh", "sa").forward_fill().over("game_id").fill_null(0)))
    rev = p.select("game_id", pl.col("order_index").alias("oi"), pl.col("period").alias("rev_per"), pl.col("sec").alias("rev_sec"),
                   pl.when(pl.col("action_type") == "Instant Replay").then(pl.col("sub_type")).alias("label"))
    c = ch.filter(pl.col("oi").is_not_null()).select("game_id", "oi", "challenger", "home").join(rev, on=["game_id", "oi"], how="left")
    rows = c.join(p, on="game_id").filter(pl.col("order_index") < pl.col("oi"))
    is_home = pl.col("challenger") == pl.col("home")
    own_to = (pl.col("action_type") == "Timeout") & (pl.col("location") == pl.when(is_home).then(pl.lit("h")).otherwise(pl.lit("v")))
    at_review = ((pl.col("period") == pl.col("rev_per")) & (pl.col("sec") == pl.col("rev_sec"))).fill_null(False)
    ctx = (rows.group_by("game_id", "oi").agg(pl.col("sh").sort_by("order_index").last(), pl.col("sa").sort_by("order_index").last(),
                                              is_home.first().alias("is_home"), (own_to & ~at_review).sum().cast(pl.Int64).alias("to_used"))
           .with_columns(pl.when(pl.col("is_home")).then(pl.col("sh") - pl.col("sa")).otherwise(pl.col("sa") - pl.col("sh")).alias("margin")))
    return (c.select("game_id", "oi", "label").unique(["game_id", "oi"], keep="first", maintain_order=True)
            .join(ctx.select("game_id", "oi", "margin", "to_used"), on=["game_id", "oi"], how="left"))


def context(inp: d.Inputs, ch: pl.DataFrame) -> pl.DataFrame:
    """review_context for every challenge with a review row, one season's play-by-play at a time."""
    out = []
    for s in sorted(ch["season"].unique().to_list()):
        cs = ch.filter((pl.col("season") == s) & pl.col("oi").is_not_null())
        if cs.height == 0:
            continue
        p = d.pbp(inp, s).filter(pl.col("game_id").is_in(cs["game_id"].unique().implode())).select(PBP_NEEDED).collect()
        out.append(review_context(p, cs))
        del p
    return pl.concat(out)


# the predicted chance of success

def coarse_call() -> pl.Expr:
    ic = pl.col("initial_call").fill_null("").str.to_lowercase()
    return (pl.when(ic.str.contains("offensive|charge")).then(pl.lit("offensive"))
            .when(ic.str.contains("loose ball")).then(pl.lit("loose_ball"))
            .when(ic.str.contains("shooting")).then(pl.lit("shooting"))
            .when(ic.str.contains("foul")).then(pl.lit("foul_other"))
            .when(ic.str.contains("possession|oob|ob$|out of bounds|ball")).then(pl.lit("possession"))
            .when(ic.str.contains("goaltend|interference")).then(pl.lit("gt_bi"))
            .otherwise(pl.lit("none")))


def league_rate_before(x: pl.DataFrame) -> pl.DataFrame:
    """season, date, lr: the league's success rate over the season's challenges on earlier dates, seeded with
    LR_PRIOR_N challenges at the previous season's rate (LR_FIRST in the first season, 2019-20); only what was known
    before the date's games. x: season, date, won (rows without a date or an outcome left out)."""
    x = x.filter(pl.col("date").is_not_null() & pl.col("won").is_not_null())
    seasons = sorted(x["season"].unique().to_list())
    full = x.group_by("season").agg(pl.col("won").mean().alias("r"))
    seed = pl.DataFrame({"season": seasons, "prev": [None, *seasons[:-1]]}, schema={"season": pl.String, "prev": pl.String}).join(
        full.rename({"season": "prev", "r": "seed"}), on="prev", how="left").with_columns(pl.col("seed").fill_null(LR_FIRST))
    daily = (x.group_by("season", "date").agg(pl.len().alias("n"), pl.col("won").sum().alias("w")).sort("season", "date")
             .with_columns(pl.col("n").cum_sum().shift(1).over("season").fill_null(0).alias("nb"),
                           pl.col("w").cum_sum().shift(1).over("season").fill_null(0).alias("wb")))
    return (daily.join(seed.select("season", "seed"), on="season", how="left")
            .select("season", "date", ((LR_PRIOR_N * pl.col("seed") + pl.col("wb")) / (LR_PRIOR_N + pl.col("nb"))).alias("lr")))


def features(ch: pl.DataFrame, tg: pl.DataFrame, ctx: pl.DataFrame) -> pl.DataFrame:
    """Every challenge (sorted by season, date, game, period and clock; `cid` its row) with coach_id, the label and the
    model's covariates; `modelled`: outcome, date and a call type from a log. ctx: review_context rows."""
    x = (ch.join(tg.select("game_id", pl.col("team").alias("challenger"), "coach_id"), on=["game_id", "challenger"], how="left")
         .join(ctx.select("game_id", "oi", "margin", "to_used", "label"), on=["game_id", "oi"], how="left")
         .with_columns(call_type().alias("ct"), coarse_call().alias("call"), late().cast(pl.Int64).alias("late"),
                       pl.when(pl.col("period") >= 5).then(pl.lit("ot")).otherwise(pl.col("period").cast(pl.String)).alias("per"),
                       pl.when(pl.col("challenger") == pl.col("home")).then(1).otherwise(0).alias("home_ch"))
         .sort("season", "date", "game_id", "period", pl.col("sec").neg(), maintain_order=True).with_row_index("cid")
         .with_columns(pl.int_range(pl.len()).over("game_id", "challenger").alias("k_in_game"), pl.col("margin").clip(-25, 25).alias("mg"),
                       pl.col("to_used").fill_null(0).clip(0, 7).alias("tou")))
    lr = league_rate_before(x.select("season", "date", "won"))
    own = (x.filter(pl.col("coach_id").is_not_null()).group_by("season", "coach_id", "date").agg(pl.len().alias("n"), pl.col("won").sum().alias("w"))
           .sort("season", "coach_id", "date")
           .with_columns(pl.col("n").cum_sum().shift(1).over("season", "coach_id").fill_null(0).alias("own_n"),
                         pl.col("w").cum_sum().shift(1).over("season", "coach_id").fill_null(0).alias("own_w")))
    daily = x.filter(pl.col("date").is_not_null()).group_by("ct", "date").agg(pl.len().alias("n"), pl.col("won").sum().alias("w"))
    win = (x.filter(pl.col("date").is_not_null()).select("cid", "ct", "date")
           .with_columns(pl.date_ranges(pl.col("date") - timedelta(days=WINDOW_DAYS), pl.col("date") - timedelta(days=1)).alias("d")).explode("d")
           .join(daily.rename({"date": "d"}), on=["ct", "d"], how="left")
           .group_by("cid").agg(pl.col("n").sum().alias("vn"), pl.col("w").sum().alias("vw")))
    x = (x.join(lr, on=["season", "date"], how="left").join(own.select("season", "coach_id", "date", "own_n", "own_w"), on=["season", "coach_id", "date"], how="left")
         .join(win, on="cid", how="left")
         .with_columns(((pl.col("own_w").fill_null(0) + W_OWN * pl.col("lr")) / (pl.col("own_n").fill_null(0) + W_OWN)).alias("own_rate"),
                       ((pl.col("vw").fill_null(0) + W_LEAGUE * pl.col("lr")) / (pl.col("vn").fill_null(0) + W_LEAGUE)).alias("v_rate"),
                       pl.col("mg").is_null().cast(pl.Int64).alias("mg_na"), pl.col("mg").fill_null(0),
                       (pl.col("k_in_game") > 0).cast(pl.Int64).alias("second"), pl.col("won").cast(pl.Int64).alias("y"),
                       (pl.col("won").is_not_null() & pl.col("date").is_not_null() & pl.col("type_from_log")
                        & pl.col("season").is_in(d.MAIN_SEASONS)).alias("modelled"))
         .sort("cid"))
    return x


def crew_rate(x: pl.DataFrame, officials: pl.DataFrame) -> pl.DataFrame:
    """cid, crew_rate: the mean over the game's officials of each one's success rate on the challenges of games he
    worked on earlier dates (every season), shrunk toward the league's rate lr with weight W_CREW; the league's rate
    where the game has no officials. Only outcomes known before the review's date count. x: cid, game_id, date, won,
    lr; officials: game_id, official_id."""
    o = officials.select("game_id", "official_id").unique()
    xo = x.select("cid", "game_id", "date", "won", "lr").join(o, on="game_id", how="inner")
    daily = (xo.filter(pl.col("date").is_not_null() & pl.col("won").is_not_null()).group_by("official_id", "date")
             .agg(pl.len().alias("n"), pl.col("won").sum().alias("w")).sort("official_id", "date")
             .with_columns(pl.col("n").cum_sum().over("official_id").alias("cn"), pl.col("w").cum_sum().over("official_id").alias("cw"))
             .select("official_id", "date", "cn", "cw"))
    j = (xo.filter(pl.col("date").is_not_null()).sort("date")
         .join_asof(daily.sort("date"), on="date", by="official_id", strategy="backward", allow_exact_matches=False, check_sortedness=False)
         .with_columns(((pl.col("cw").fill_null(0) + W_CREW * pl.col("lr")) / (pl.col("cn").fill_null(0) + W_CREW)).alias("r"))
         .group_by("cid").agg(pl.col("r").mean().alias("crew_rate")))
    return (x.select("cid", "lr").join(j, on="cid", how="left")
            .select("cid", pl.coalesce("crew_rate", "lr").alias("crew_rate")))


def foul_trouble(p: pl.DataFrame, ch: pl.DataFrame) -> pl.DataFrame:
    """game_id, oi, ft (the most personal fouls any of the challenger's players on the floor at the review row had
    before the call), ft_trouble (ft at least the period number plus one, five from the 4th period on) and ft_na (no
    lineup on the review row). A foul counts when it came in an earlier period or more than FT_GAP seconds before the
    review's clock: the challenged foul's own row is gone when the call is overturned (a row before the review for 99% of
    failed foul challenges and 33% of successful ones), so it must not count. p: play-by-play rows with game_id, order_index, period, sec, action_type, description,
    person_id, location and the ten LINEUP columns; ch: game_id, oi, challenger, home."""
    rev = (p.select("game_id", pl.col("order_index").alias("oi"), pl.col("period").alias("rp"), pl.col("sec").alias("rs"),
                    pl.concat_list(LINEUP).list.drop_nulls().alias("floor")))
    c = (ch.select("game_id", "oi", "challenger", "home").unique(["game_id", "oi", "challenger"]).join(rev, on=["game_id", "oi"], how="left")
         .with_columns(pl.when(pl.col("challenger") == pl.col("home")).then(pl.lit("h")).otherwise(pl.lit("v")).alias("side")))
    f = (p.filter(pl.col("action_type") == "Foul")
         .select("game_id", "order_index", "period", "sec", "person_id", "location",
                 pl.col("description").str.extract(r"\(P(\d+)", 1).cast(pl.Int64, strict=False).alias("pf"))
         .filter(pl.col("pf").is_not_null() & pl.col("person_id").is_not_null()))
    j = (c.join(f, on="game_id", how="inner")
         .filter((pl.col("location") == pl.col("side")) & (pl.col("order_index") < pl.col("oi"))
                 & ((pl.col("period") < pl.col("rp")) | ((pl.col("period") == pl.col("rp")) & (pl.col("sec") > pl.col("rs") + FT_GAP))))
         .filter(pl.col("floor").list.contains(pl.col("person_id")))
         .group_by("game_id", "oi", "challenger").agg(pl.col("pf").max().alias("ft")))
    out = c.join(j, on=["game_id", "oi", "challenger"], how="left").with_columns(
        pl.col("ft").fill_null(0).cast(pl.Int64), (pl.col("floor").list.len().fill_null(0) == 0).cast(pl.Int64).alias("ft_na"))
    return out.with_columns(
        pl.when(pl.col("ft_na") == 1).then(0).otherwise(pl.col("ft")).alias("ft"),
        ((pl.col("ft_na") == 0) & (pl.col("ft") >= pl.min_horizontal(pl.col("rp") + 1, pl.lit(5)))).cast(pl.Int64).alias("ft_trouble")
    ).select("game_id", "oi", "challenger", "ft", "ft_trouble", "ft_na")


def foul_context(inp: d.Inputs, ch: pl.DataFrame) -> pl.DataFrame:
    """foul_trouble for every challenge with a review row, one season's play-by-play (with its lineups) at a time."""
    out = []
    for s in sorted(ch["season"].unique().to_list()):
        cs = ch.filter((pl.col("season") == s) & pl.col("oi").is_not_null())
        if cs.height == 0:
            continue
        p = (pl.scan_parquet(inp.path("hoopr", "hoopr", f"nba_play_by_play_{d.END_YEAR[s]}.parquet"))
             .filter(pl.col("game_id").is_in(cs["game_id"].unique().implode()))
             .select("game_id", "order_index", "period", "action_type", "description", "person_id", "location", *LINEUP,
                     d.pbp_seconds(pl.col("clock")).alias("sec")).collect())
        out.append(foul_trouble(p, cs))
        del p
    return pl.concat(out)


def with_extra(feat: pl.DataFrame, officials: pl.DataFrame, fc: pl.DataFrame) -> pl.DataFrame:
    """features() rows with EXTRA_NUMS: crew_rate, and the foul-trouble columns. A challenge without a review row or a
    lineup (22 of 6,759 modelled) takes the mean of its period (of all periods where the period has none); an indicator
    for so few rows can separate a training fold's outcomes. ft_na marks them."""
    x = feat.join(crew_rate(feat, officials), on="cid", how="left").join(fc, on=["game_id", "oi", "challenger"], how="left")
    x = x.with_columns(pl.col("ft_na").fill_null(1)).with_columns(
        *[pl.when(pl.col("ft_na") == 0).then(pl.col(c)).cast(pl.Float64).alias(c) for c in ("ft", "ft_trouble")])
    x = x.with_columns(*[pl.coalesce(pl.col(c), pl.col(c).mean().over("per"), pl.col(c).mean()).alias(c) for c in ("ft", "ft_trouble")])
    if x.height != feat.height:
        raise ValueError("extra features are not unique per challenge")
    return x


def design(m: pl.DataFrame, levels: dict[str, list[str]], nums: Sequence[str] = NUMS) -> tuple[np.ndarray, list[str]]:
    """Intercept, nums (mg2 = mg^2) and a dummy for every level but the first of each of CATS."""
    m = m.with_columns((pl.col("mg") ** 2).alias("mg2"))
    cols, names = [np.ones(m.height)], ["const"]
    for v in nums:
        cols.append(m[v].cast(pl.Float64).to_numpy())
        names.append(v)
    for c in CATS:
        vals = m[c].to_numpy()
        for lev in levels[c][1:]:
            cols.append((vals == lev).astype(float))
            names.append(f"{c}[{lev}]")
    return np.column_stack(cols), names


def independent(x: np.ndarray) -> list[int]:
    """Columns kept left to right when each adds to the rank (nested categories make the design rank-deficient; the
    fitted probabilities do not depend on which redundant column goes)."""
    keep: list[int] = []
    for j in range(x.shape[1]):
        if np.linalg.matrix_rank(x[:, [*keep, j]]) == len(keep) + 1:
            keep.append(j)
    return keep


def fold_ids(games: Sequence[str], rng: np.random.Generator, k: int = FOLDS) -> dict[str, int]:
    """A fold for every game, drawn in the order given."""
    return dict(zip(games, rng.integers(0, k, len(games)).tolist()))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def separates(v: np.ndarray, y: np.ndarray) -> bool:
    """A 0/1 column whose ones all have the same outcome: its logit coefficient has no maximum."""
    on = v == 1
    return bool(np.isin(v, (0, 1)).all() and 0 < on.sum() < len(v) and (y[on].min() == y[on].max()))


def cross_fit(m: pl.DataFrame, fold: str = "fold", nums: Sequence[str] = NUMS) -> np.ndarray:
    """Predicted success of each row from the logit fitted on the other folds. A category level that appears in a fold
    but in none of its training rows is refused; an indicator that separates the training outcomes is left out of that
    fold's fit."""
    levels = {c: sorted(m[c].unique().to_list()) for c in CATS}
    x, _ = design(m, levels, nums)
    y = m["y"].cast(pl.Float64).to_numpy()
    f = m[fold].to_numpy()
    p = np.full(m.height, np.nan)
    for k in sorted(set(f.tolist())):
        te, tr = f == k, f != k
        missing = [f"{c} {v}" for c in CATS for v in set(m.filter(pl.Series(te))[c].to_list()) - set(m.filter(pl.Series(tr))[c].to_list())]
        if missing:
            raise ValueError(f"fold {k}: levels absent from the training rows: {sorted(missing)}")
        keep = [j for j in independent(x[tr]) if not separates(x[tr][:, j], y[tr])]
        b, _ = stats.logit(x[tr][:, keep], y[tr])
        p[te] = _sigmoid(x[te][:, keep] @ b)
    return p


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney, ties as one half)."""
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    first = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    ranks = (first + (cnt + 1) / 2)[inv]
    n1 = float(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ex_ante(feat: pl.DataFrame, rng: np.random.Generator, games: Sequence[str] | None = None,
            nums: Sequence[str] = NUMS) -> tuple[pl.DataFrame, dict]:
    """Cross-fitted p for the modelled challenges (cid, p) and the fit's diagnostics. Folds are drawn for the games in
    `games` order (default: sorted game ids). Log rows without a game (unmatched to the play-by-play) form one group,
    keyed ""."""
    m = feat.filter(pl.col("modelled")).with_columns(pl.col("game_id").fill_null("").alias("fold_key"))
    games = sorted(m["fold_key"].unique().to_list()) if games is None else ["" if g is None else g for g in games]
    m = m.with_columns(pl.col("fold_key").replace_strict(fold_ids(games, rng), return_dtype=pl.Int64).alias("fold"))
    p = cross_fit(m, nums=nums)
    y = m["y"].to_numpy()
    diag = {"challenges": feat.height, "modelled": m.height, "margin_missing": int(m["mg_na"].sum()),
            "by_source": dict(feat.group_by("source").len().sort("source").iter_rows()), "auc": auc(y, p),
            "brier": float(np.mean((y - p) ** 2)), "brier_constant": float(np.mean((y - y.mean()) ** 2)),
            "p_quantiles": np.quantile(p, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist()}
    return m.select("cid").with_columns(pl.Series("p", p)), diag


# the previous challenge on the coach-game panel

def last_in_game(ch: pl.DataFrame, tg: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """coach_id, game_id and cols of the coach's last challenge in the game (ordered as panel.coach_games orders them).
    ch: challenges with game_id, team, period, sec and cols."""
    return (ch.join(tg.select("game_id", "team", "coach_id"), on=["game_id", "team"], how="inner")
            .sort("coach_id", "game_id", "period", pl.col("sec"), descending=[False, False, False, True], maintain_order=True)
            .group_by("coach_id", "game_id").agg(pl.col(cols).last()))


def with_previous(pn: pl.DataFrame, last: pl.DataFrame, seasons: list[str]) -> pl.DataFrame:
    """rejection.full_game rows with prev_<col> for every column of `last`: the last challenge of the game of the
    coach's previous challenge (prev_gid)."""
    cols = [c for c in last.columns if c not in ("coach_id", "game_id")]
    f = rj.full_game(pn, seasons)
    clash = [f"prev_{c}" for c in cols if f"prev_{c}" in f.columns]
    if clash:
        raise ValueError(f"columns already in the panel: {clash}")
    out = f.join(last.rename({"game_id": "prev_gid", **{c: f"prev_{c}" for c in cols}}), on=["coach_id", "prev_gid"], how="left")
    if out.height != f.height:
        raise ValueError("last challenges are not unique per coach and game")
    return out


def _t(r: stats.Fit, v: str) -> tuple[float, float, float]:
    return r.b(v), r.se(v), r.p(v)


def outcome_bias(f: pl.DataFrame) -> dict:
    """The previous failure by tercile of its predicted chance, and split into expected failure and surprise, on panel rows
    whose previous challenge, with a prediction (prev_fail, prev_p), came in the coach's immediately previous game (gap 1)."""
    g = f.filter(pl.col("prev_fail").is_not_null() & pl.col("prev_p").is_not_null() & (pl.col("gap") == 1))
    lo, hi = g["prev_p"].quantile(1 / 3), g["prev_p"].quantile(2 / 3)
    g = g.with_columns(pl.when(pl.col("prev_p") < lo).then(pl.lit("low")).when(pl.col("prev_p") < hi).then(pl.lit("mid")).otherwise(pl.lit("high")).alias("terc"),
                       (1 - pl.col("prev_p")).alias("exp_fail"))
    g = g.with_columns((pl.col("prev_fail") - pl.col("exp_fail")).alias("surprise"),
                       *[(pl.col("prev_fail") * (pl.col("terc") == t).cast(pl.Int64)).alias(f"fail_{t}") for t in ("low", "mid", "high")],
                       *[(pl.col("terc") == t).cast(pl.Int64).alias(f"t_{t}") for t in ("mid", "high")])
    base = stats.ols(g, "any_ch", ["prev_fail"], FE, "coach_id")
    terc = stats.ols(g, "any_ch", ["fail_low", "fail_mid", "fail_high", "t_mid", "t_high"], FE, "coach_id")
    es = stats.ols(g, "any_ch", ["exp_fail", "surprise"], FE, "coach_id")
    table = (g.group_by("terc").agg(pl.len().alias("n"), pl.col("prev_p").mean().alias("p_mean"), pl.col("prev_fail").mean().alias("fail_rate"),
                                    pl.col("any_ch").mean().alias("next_any")).sort("terc"))
    return {"n": base.n, "coaches": base.clusters, "mean": base.mean_y, "cuts": (lo, hi), "by_tercile": table, "baseline": _t(base, "prev_fail"),
            "tercile": {t: _t(terc, f"fail_{t}") for t in ("low", "mid", "high")}, "tercile_main": {t: _t(terc, f"t_{t}") for t in ("mid", "high")},
            "high_minus_low": terc.lincom({"fail_high": 1.0, "fail_low": -1.0}), "expected": _t(es, "exp_fail"), "surprise": _t(es, "surprise"),
            "equality": es.lincom({"exp_fail": 1.0, "surprise": -1.0})}


# check 41: which failures are followed by fewer challenges, by the failed challenge's predicted
# chance and by its timing

def mean_prediction(feat: pl.DataFrame, seeds: Sequence[int], nums: Sequence[str] = NUMS) -> tuple[pl.DataFrame, dict]:
    """ex_ante's cross-fitted p averaged over the fold draws of `seeds` (cid, p), so that no result hangs on one draw,
    with the averaged p's AUC, the draws' spread per challenge and the spread across challenges."""
    ps, cid = [], None
    for sd in seeds:
        pred = ex_ante(feat, np.random.default_rng(sd), nums=nums)[0].sort("cid")
        ps.append(pred["p"].to_numpy())
        cid = pred["cid"]
    a = np.vstack(ps)
    p = a.mean(axis=0)
    y = feat.filter(pl.col("modelled")).sort("cid")["y"].to_numpy()
    return pl.DataFrame({"cid": cid, "p": p}), {"draws": len(ps), "auc": auc(y, p), "sd_draws": float(a.std(axis=0).mean()), "sd_challenges": float(p.std())}


def forward_prediction(feat: pl.DataFrame) -> pl.DataFrame:
    """cid, p: the logit without season effects fitted on the seasons before the challenge's (null in the first)."""
    m = feat.filter(pl.col("modelled")).sort("cid")
    cats = [c for c in CATS if c != "season"]
    x, _ = design(m, {**{c: sorted(m[c].unique().to_list()) for c in cats}, "season": m["season"].unique().to_list()[:1]})
    y, se = m["y"].cast(pl.Float64).to_numpy(), m["season"].to_numpy()
    p = np.full(m.height, np.nan)
    for sn in sorted(set(se.tolist()))[1:]:
        tr, te = np.array([v < sn for v in se]), se == sn
        keep = [j for j in independent(x[tr]) if not separates(x[tr][:, j], y[tr])]
        b, _ = stats.logit(x[tr][:, keep], y[tr])
        p[te] = _sigmoid(x[te][:, keep] @ b)
    return m.select("cid").with_columns(pl.Series("p", p).fill_nan(None))


def next_challenge(f: pl.DataFrame, pn: pl.DataFrame, last: pl.DataFrame) -> pl.DataFrame:
    """The placebo in time: rows of f whose coach challenges in the NEXT game of the season, with that challenge's
    next_fail and next_<col> for the other columns of last (coach_id, game_id, won, ...)."""
    nx = pn.filter(pl.col("n") > 0).select("coach_id", "season", (pl.col("gi") - 1).alias("gi"), pl.col("game_id").alias("next_gid"))
    ren = {c: f"next_{c}" for c in last.columns if c not in ("coach_id", "game_id")}
    return (f.join(nx, on=["coach_id", "season", "gi"], how="inner")
            .join(last.rename({"game_id": "next_gid", **ren}), on=["coach_id", "next_gid"], how="inner")
            .with_columns((~pl.col("next_won")).cast(pl.Int64).alias("next_fail")))


def by_tercile(g: pl.DataFrame, fail: str, p: str) -> dict:
    """any_ch on fail (0/1) within terciles of p, tercile effects and FE, clusters coach: the failure-minus-success
    difference in each tercile and high minus low."""
    g = g.filter(pl.col(fail).is_not_null() & pl.col(p).is_not_null())
    lo, hi = g[p].quantile(1 / 3), g[p].quantile(2 / 3)
    g = g.with_columns(pl.when(pl.col(p) < lo).then(pl.lit("low")).when(pl.col(p) < hi).then(pl.lit("mid")).otherwise(pl.lit("high")).alias("terc"))
    g = g.with_columns(*[(pl.col(fail) * (pl.col("terc") == t).cast(pl.Int64)).alias(f"fail_{t}") for t in ("low", "mid", "high")],
                       *[(pl.col("terc") == t).cast(pl.Int64).alias(f"t_{t}") for t in ("mid", "high")])
    r = stats.ols(g, "any_ch", ["fail_low", "fail_mid", "fail_high", "t_mid", "t_high"], FE, "coach_id")
    return {"n": r.n, "coaches": r.clusters, "counts": dict(g.group_by("terc").len().iter_rows()), "p_mean": dict(g.group_by("terc").agg(pl.col(p).mean()).iter_rows()),
            **{t: _t(r, f"fail_{t}") for t in ("low", "mid", "high")}, "high_minus_low": r.lincom({"fail_high": 1.0, "fail_low": -1.0})}


def by_timing(g: pl.DataFrame, fail: str, late_: str) -> dict:
    """any_ch on fail after an early and after a late challenge (late: the last two minutes of the 4th or overtime), a
    late effect and FE, clusters coach."""
    g = g.filter(pl.col(fail).is_not_null() & pl.col(late_).is_not_null()).with_columns(
        (pl.col(fail) * (1 - pl.col(late_))).alias("fail_early"), (pl.col(fail) * pl.col(late_)).alias("fail_late"))
    r = stats.ols(g, "any_ch", ["fail_early", "fail_late", late_], FE, "coach_id")
    return {"n": r.n, "coaches": r.clusters, "n_late": int(g[late_].sum()), "early": _t(r, "fail_early"), "late": _t(r, "fail_late"),
            "late_minus_early": r.lincom({"fail_late": 1.0, "fail_early": -1.0})}


def by_chance(g: pl.DataFrame, fail: str, p: str, beside: Sequence[str] = ()) -> dict:
    """any_ch on fail, p (in SDs from its mean) and their product (slope), with each 0/1 column of `beside` and its
    product with fail, FE, clusters coach."""
    g = g.filter(pl.col(fail).is_not_null() & pl.col(p).is_not_null())
    g = g.with_columns(((pl.col(p) - pl.col(p).mean()) / pl.col(p).std()).alias("z")).with_columns((pl.col(fail) * pl.col("z")).alias("fz"))
    xs = [fail, "z", "fz"]
    for c in beside:
        g = g.with_columns((pl.col(fail) * pl.col(c)).alias(f"fail_x_{c}"))
        xs += [c, f"fail_x_{c}"]
    r = stats.ols(g, "any_ch", xs, FE, "coach_id")
    return {"n": r.n, "at_mean": _t(r, fail), "slope": _t(r, "fz"), **{f"fail x {c}": _t(r, f"fail_x_{c}") for c in beside}}


def season_rank() -> pl.Expr:
    """p_rank: the predicted chance's rank among the challenges of the same season and call type, as a share. Success
    rises over the seasons and so does the response to a failure, so ranks across seasons would mix the two."""
    return ((pl.col("p").rank() / pl.col("p").count()).over("season", "ct")).alias("p_rank")


def against_none(f: pl.DataFrame) -> dict:
    """any_ch after a game with a failed or successful, early or late challenge, against a game without a challenge one
    game back (FE, clusters coach); the coach's first game of a season is left out. f: gi, gap, prev_fail, prev_late."""
    kinds = {"early failure": (1, 0), "early success": (0, 0), "late failure": (1, 1), "late success": (0, 1)}
    h = f.filter(pl.col("gi") > 0).with_columns(
        *[((pl.col("gap") == 1) & (pl.col("prev_fail") == a) & (pl.col("prev_late") == b)).fill_null(False).cast(pl.Int64).alias(k) for k, (a, b) in kinds.items()])
    r = stats.ols(h, "any_ch", list(kinds), FE, "coach_id")
    return {"n": r.n, "coaches": r.clusters, **{k: _t(r, k) for k in kinds}, "early minus late failure": r.lincom({"early failure": 1.0, "late failure": -1.0}),
            "early minus late success": r.lincom({"early success": 1.0, "late success": -1.0})}


# review labels

def outcome_type() -> pl.Expr:
    """success, stands ("Ruling Stands"), support ("Support Ruling") or other (no review row, or another label)."""
    lab = pl.col("label").fill_null("")
    return (pl.when(pl.col("won")).then(pl.lit("success")).when(lab.str.contains("Ruling Stands")).then(pl.lit("stands"))
            .when(lab.str.contains("Support Ruling")).then(pl.lit("support")).otherwise(pl.lit("other")).alias("otype"))


def review_labels(f: pl.DataFrame) -> dict:
    """Any challenge on the previous outcome's type (success the reference), all seasons and by era; test stands minus
    support. f: panel rows with prev_otype."""
    g = f.filter(pl.col("prev_otype").is_not_null()).with_columns(
        *[(pl.col("prev_otype") == t).cast(pl.Int64).alias(f"prev_{t}") for t in ("stands", "support", "other")])
    xs = ["prev_stands", "prev_support", "prev_other"]

    def one(x: pl.DataFrame) -> dict:
        r = stats.ols(x, "any_ch", xs, FE, "coach_id")
        return {"n": r.n, "coaches": r.clusters, "mean": r.mean_y, **{v[5:]: _t(r, v) for v in xs},
                "test": r.lincom({"prev_stands": 1.0, "prev_support": -1.0})}

    return {"all": one(g), "before": one(g.filter(pl.col("season") < ERA2)), "from": one(g.filter(pl.col("season") >= ERA2))}


# check 15: instruments

def leave_game_out(c: pl.DataFrame) -> pl.DataFrame:
    """c with lo_fail and lo_n: the failure rate and number of challenges of the same call type (ct) on the game's date
    and the days either side, the game's own challenges left out (null when none remain)."""
    c = c.with_columns((~pl.col("won")).cast(pl.Int64).alias("fail_"))
    dated = c.filter(pl.col("date").is_not_null())
    daily = dated.group_by("ct", "date").agg(pl.len().cast(pl.Int64).alias("n"), pl.col("fail_").sum().alias("f"))
    own = c.group_by("game_id", "ct").agg(pl.len().cast(pl.Int64).alias("n_own"), pl.col("fail_").sum().alias("f_own"))
    w = (dated.select("game_id", "ct", "date").unique()
         .with_columns(pl.date_ranges(pl.col("date") - timedelta(days=1), pl.col("date") + timedelta(days=1)).alias("d")).explode("d")
         .join(daily.rename({"date": "d"}), on=["ct", "d"], how="left").group_by("game_id", "ct").agg(pl.col("n").sum(), pl.col("f").sum())
         .join(own, on=["game_id", "ct"], how="left")
         .with_columns(((pl.col("f") - pl.col("f_own")) / (pl.col("n") - pl.col("n_own"))).fill_nan(None).alias("lo_fail"),
                       (pl.col("n") - pl.col("n_own")).alias("lo_n")))
    return c.drop("fail_").join(w.select("game_id", "ct", "lo_fail", "lo_n"), on=["game_id", "ct"], how="left")


def instruments(f: pl.DataFrame) -> dict:
    """On panel rows with a previous challenge (prev_fail, prev_ct, prev_lo_fail, prev_lo_n): baseline, Z1
    and Z2 first stages (with F) and reduced forms; Z2 also with the own outcome held fixed."""
    g = f.filter(pl.col("prev_fail").is_not_null()).with_columns(
        ((pl.col("prev_ct") == "oob") & (pl.col("season") >= RC_FROM)).cast(pl.Int64).alias("z_rc"))
    fe = [*FE, "prev_ct"]

    def fit(x: pl.DataFrame, y: str, xs: list[str]) -> stats.Fit:
        return stats.ols(x, y, xs, fe, "coach_id")

    base, z1f, z1r = fit(g, "any_ch", ["prev_fail"]), fit(g, "prev_fail", ["z_rc"]), fit(g, "any_ch", ["z_rc"])
    g2 = g.filter(pl.col("prev_lo_fail").is_not_null() & (pl.col("prev_lo_n") >= 5))
    z2f, z2r, z2h = fit(g2, "prev_fail", ["prev_lo_fail"]), fit(g2, "any_ch", ["prev_lo_fail"]), fit(g2, "any_ch", ["prev_lo_fail", "prev_fail"])
    return {"n": base.n, "mean": base.mean_y, "prev_oob": float((g["prev_ct"] == "oob").mean()), "z_rc_ones": int(g["z_rc"].sum()),
            "baseline": _t(base, "prev_fail"), "z1_first": _t(z1f, "z_rc"), "z1_F": (z1f.b("z_rc") / z1f.se("z_rc")) ** 2,
            "z1_first_mean": z1f.mean_y, "z1_reduced": _t(z1r, "z_rc"),
            "z2_n": z2f.n, "z2_mean": float(g2["prev_lo_fail"].mean()), "z2_sd": float(g2["prev_lo_fail"].std()),
            "z2_first": _t(z2f, "prev_lo_fail"), "z2_F": (z2f.b("prev_lo_fail") / z2f.se("prev_lo_fail")) ** 2,
            "z2_reduced": _t(z2r, "prev_lo_fail"), "z2_holding_own": _t(z2h, "prev_lo_fail"), "z2_holding_own_prev_fail": _t(z2h, "prev_fail")}
