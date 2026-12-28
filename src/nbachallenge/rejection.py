"""The response to a failed challenge and its trial-level checks. numpy; polars for the data.

Trial-level linear probability model: challenged on the incorrect-call indicator, each shift variable on correct calls
(v x (1 - wrong): false alarms) and on incorrect calls (v x wrong: hits), season, call-kind and coach effects and an
overtime indicator; standard errors clustered by coach. The shift on incorrect calls equals the interaction model's
prev_fail + wrong:prev_fail.
"""

import numpy as np
import polars as pl

from nbachallenge import sdt, stats

ERA2 = "2023-24"
FE = ["season", "kind", "coach_id"]


def prepare(tr: pl.DataFrame) -> pl.DataFrame:
    """Trials with a previous challenge this season, with wrong, prev_fail, lead_fail, ot, mg (margin clipped at 10),
    ahead, absm."""
    return (tr.filter(pl.col("prev_won").is_not_null())
            .with_columns(pl.col("signal").cast(pl.Int64).alias("wrong"), (~pl.col("prev_won")).cast(pl.Int64).alias("prev_fail"),
                          (~pl.col("lead_won")).cast(pl.Int64).alias("lead_fail"), (pl.col("period") >= 5).cast(pl.Int64).alias("ot"),
                          pl.col("margin").clip(-10, 10).alias("mg"), (pl.col("margin") > 0).cast(pl.Int64).alias("ahead"),
                          pl.col("margin").abs().alias("absm"))
            .with_columns((pl.col("mg") ** 2).alias("mg2")))


def lpm(el: pl.DataFrame, shifts: list[str], fe: list[str] | None = None, num: list[str] | None = None, extra: list[str] | None = None,
        wrong_by_kind: bool = False) -> dict:
    """The model above; returns, for each shift, (estimate, se, p) on correct and on incorrect calls; extra variables
    (not split by the call's correctness) with theirs; and n, coaches, mean, incorrect calls."""
    fe = FE if fe is None else fe
    num = ["ot"] if num is None else num
    extra = extra or []
    d = el.with_columns(pl.col("challenged").cast(pl.Int64).alias("y"), pl.col("signal").cast(pl.Int64).alias("wrong"),
                        *[(pl.col(v) * (1 - pl.col("signal").cast(pl.Int64))).alias(f"c_{v}") for v in shifts],
                        *[(pl.col(v) * pl.col("signal").cast(pl.Int64)).alias(f"w_{v}") for v in shifts])
    xs = ["wrong", *[f"c_{v}" for v in shifts], *[f"w_{v}" for v in shifts], *extra, *num]
    if wrong_by_kind:
        d = d.with_columns((pl.col("wrong") * (pl.col("kind") == "oob").cast(pl.Int64)).alias("wrong_oob"))
        xs.append("wrong_oob")
    d = d.drop_nulls(["y", *xs, *fe, "coach_id"])
    r = stats.ols(d, "y", xs, fe, "coach_id")
    out: dict = {"n": r.n, "coaches": r.clusters, "mean": r.mean_y, "incorrect": int(d["wrong"].sum()), "wrong": (r.b("wrong"), r.se("wrong"), r.p("wrong"))}
    for v in shifts:
        out[v] = {"correct": (r.b(f"c_{v}"), r.se(f"c_{v}"), r.p(f"c_{v}")), "incorrect": (r.b(f"w_{v}"), r.se(f"w_{v}"), r.p(f"w_{v}"))}
    for v in extra:
        out[v] = (r.b(v), r.se(v), r.p(v))
    return out


def season_experience(pn: pl.DataFrame) -> pl.DataFrame:
    """exp_s: the coach's challenges in earlier games of the same season (by date, then seq), per coach-game."""
    return (pn.sort("coach_id", "season", "date", "seq", nulls_last=True)
            .with_columns(pl.col("n").cum_sum().shift(1).over("coach_id", "season").fill_null(0).alias("exp_s"))
            .select("coach_id", "game_id", "exp_s"))


def experience_terms(el: pl.DataFrame, col: str, cuts: tuple[float, float] | None = None) -> tuple[pl.DataFrame, tuple[float, float]]:
    """Experience shifters from the count col: lx (log(1 + col), centred on el), pf_lx (prev_fail x lx), tercile (1-3,
    cut at the col's thirds on el unless cuts are given), t2, t3 and pf_t1..pf_t3 (prev_fail within each tercile)."""
    if cuts is None:
        q = el[col].drop_nulls().quantile
        cuts = (float(q(1 / 3, "linear")), float(q(2 / 3, "linear")))
    lx = pl.col(col).cast(pl.Float64).log1p()
    x = el.with_columns((lx - lx.mean()).alias("lx"),
                        pl.when(pl.col(col).is_null()).then(None).when(pl.col(col) <= cuts[0]).then(1).when(pl.col(col) <= cuts[1]).then(2).otherwise(3).alias("tercile"))
    x = x.with_columns((pl.col("prev_fail") * pl.col("lx")).alias("pf_lx"),
                       *[(pl.col("tercile") == k).cast(pl.Int64).alias(f"t{k}") for k in (2, 3)],
                       *[(pl.col("prev_fail") * (pl.col("tercile") == k).cast(pl.Int64)).alias(f"pf_t{k}") for k in (1, 2, 3)])
    return x, cuts

def recent_previous(tr: pl.DataFrame) -> pl.DataFrame:
    """prev_won redefined as the outcome of the coach's most recent challenge, an earlier one in the same game included.
    After challenges earlier in the game, prev_won is True when all of them succeeded, False when all failed, and null
    when they were mixed (the order is not kept). A challenge held after one in the game (from 2023-24) follows a
    success; the other cases are challenged trials, which count as held."""
    inner = (pl.when(pl.col("won_prior") == pl.col("n_prior")).then(pl.lit(True))
             .when(pl.col("won_prior") == 0).then(pl.lit(False)).otherwise(pl.lit(None, dtype=pl.Boolean)))
    return tr.with_columns(pl.when(pl.col("n_prior") > 0).then(inner).otherwise(pl.col("prev_won")).alias("prev_won"))

def by_previous(el: pl.DataFrame, reps: int, rng: np.random.Generator) -> dict:
    """Hit and false-alarm rates, d' and c by the previous outcome; failure minus success with the coach bootstrap."""
    x = el.filter(pl.col("prev") != "none")
    return {"table": sdt.rate_table(x, "prev"), "diff": sdt.boot_diff(x, "fail", "success", reps, rng)}


def states(tr: pl.DataFrame, pn: pl.DataFrame) -> pl.DataFrame:
    """All trials, those without a previous challenge this season included (the reference): wrong, prev_fail and
    prev_succ (both 0 without a previous challenge), ot, and lgi = log(1 + the game's order in the coach's season, gi)."""
    return (tr.join(pn.select("coach_id", "game_id", "gi"), on=["coach_id", "game_id"], how="left")
            .with_columns(pl.col("signal").cast(pl.Int64).alias("wrong"), (pl.col("prev") == "fail").cast(pl.Int64).alias("prev_fail"),
                          (pl.col("prev") == "success").cast(pl.Int64).alias("prev_succ"), (pl.col("period") >= 5).cast(pl.Int64).alias("ot"),
                          pl.col("gi").cast(pl.Float64).log1p().alias("lgi")))


def gap_bins(el: pl.DataFrame, bins: list[tuple[str, int, int]]) -> pl.DataFrame:
    """For each bin (name, lo, hi) of games since the previous challenge (gap): the bin indicator and pf_<name>, the
    previous failure within the bin. Between that challenge and this game the coach made no other challenge."""
    x = el.with_columns(*[pl.col("gap").is_between(lo, hi).cast(pl.Int64).alias(n) for n, lo, hi in bins])
    return x.with_columns(*[(pl.col("prev_fail") * pl.col(n)).alias(f"pf_{n}") for n, _, _ in bins])


def direction_surplus(f: pl.DataFrame, reps: int, rng: np.random.Generator, strata: tuple[str, ...] = ("coach_id", "season")) -> dict:
    """The direction test of Selten, Abbink and Cox (2005, pp. 9-10), adapted: coach-games right after a coach-game
    with a challenge (fail_1 or succ_1), any_ch the decision. For each coach, r = the share of games with a challenge
    after a failure and p = its expectation when the outcomes are permuted within the coach's seasons with the game
    sequence fixed (exact: each season's mean weighted by its failures); the surplus s = p - r is positive when the
    coach challenges less after a failure, the direction ex-post rationality indicates. Coaches with both outcomes.
    Across coaches: mean and median s, the share with s > 0, the one-sided Wilcoxon signed-rank p (zeros dropped, as
    in the paper) and a permutation p for the mean s (outcomes permuted within strata reps times)."""
    from scipy.stats import wilcoxon
    x = f.filter((pl.col("fail_1") == 1) | (pl.col("succ_1") == 1)).select(*strata, pl.col("fail_1").alias("lab"), "any_ch")
    keep = x.group_by("coach_id").agg(pl.col("lab").sum().alias("nf"), pl.len().alias("n")).filter((pl.col("nf") > 0) & (pl.col("nf") < pl.col("n")))
    x = x.join(keep.select("coach_id"), on="coach_id")
    ex = (x.group_by(list(strata)).agg(pl.col("lab").sum().alias("nf_s"), pl.col("any_ch").mean().alias("m_s"))
          .group_by("coach_id").agg(((pl.col("nf_s") * pl.col("m_s")).sum() / pl.col("nf_s").sum()).alias("p")))

    def surplus(lab: pl.Expr, u: np.ndarray | None = None) -> pl.DataFrame:
        r = (x if u is None else x.with_columns(pl.Series("_u", u))).with_columns(lab.alias("l")).group_by("coach_id").agg(((pl.col("l") * pl.col("any_ch")).sum() / pl.col("l").sum()).alias("r"))
        return r.join(ex, on="coach_id").with_columns((pl.col("p") - pl.col("r")).alias("s")).sort("coach_id")
    obs = surplus(pl.col("lab"))
    s = obs["s"].to_numpy()
    nz = s[np.abs(s) > 1e-12]
    wp = float(wilcoxon(nz, alternative="greater").pvalue) if nz.size else float("nan")
    # one random key per game: polars' shuffle(seed).over() gives strata of equal size the same permutation
    perm = [float(surplus(pl.col("lab").sort_by("_u").over(list(strata)), rng.random(x.height))["s"].mean()) for _ in range(reps)]
    pp = (1 + sum(v >= s.mean() for v in perm)) / (1 + reps) if reps else float("nan")
    return {"coaches": obs.height, "games": x.height, "mean_s": float(s.mean()), "median_s": float(np.median(s)), "share_pos": float((s > 0).mean()),
            "share_neg": float((s < 0).mean()), "wilcoxon_p": wp, "perm_p": pp, "by_coach": obs.to_dict(as_series=False)}


def miss_panel(pn: pl.DataFrame, tr: pl.DataFrame, report_games: set[str]) -> pl.DataFrame:
    """Check 32, the lost-opportunity condition of learning direction theory: per coach-game, report (the game has an
    L2M report), miss (the report grades an incorrect call against the coach's team that he left unchallenged, among
    the opportunities tr, which carry coach_id, game_id, signal, challenged), and the same for the coach's previous and
    next game of the season (prev_report, prev_miss, next_report, next_miss; null at the season's ends)."""
    m = (tr.filter(pl.col("signal") & ~pl.col("challenged")).group_by("coach_id", "game_id").agg(pl.len().alias("_m"))
         .with_columns(pl.col("coach_id").cast(pn.schema["coach_id"])))
    x = (pn.join(m, on=["coach_id", "game_id"], how="left").sort("coach_id", "season", "gi")
         .with_columns(pl.col("game_id").is_in(list(report_games)).cast(pl.Int64).alias("report"), (pl.col("_m").fill_null(0) > 0).cast(pl.Int64).alias("miss"))
         .drop("_m"))
    by = ["coach_id", "season"]
    return x.with_columns(pl.col("report").shift(1).over(by).alias("prev_report"), pl.col("miss").shift(1).over(by).alias("prev_miss"),
                          pl.col("report").shift(-1).over(by).alias("next_report"), pl.col("miss").shift(-1).over(by).alias("next_miss"))


# the full-game panel

def full_game(pn: pl.DataFrame, seasons: list[str]) -> pl.DataFrame:
    """Coach-games of the seasons: any_ch, prev_fail, lead_fail (null without a previous / next challenge), era2."""
    return (pn.filter(pl.col("season").is_in(seasons))
            .with_columns((pl.col("n") > 0).cast(pl.Int64).alias("any_ch"), (~pl.col("prev_won")).cast(pl.Int64).alias("prev_fail"),
                          (~pl.col("lead_won")).cast(pl.Int64).alias("lead_fail"), (pl.col("season") >= ERA2).cast(pl.Int64).alias("era2")))


def next_game(f: pl.DataFrame, xs: list[str], tests: list[dict[str, float]] | None = None) -> dict:
    """any_ch on xs with coach, season and week effects, clusters coach."""
    r = stats.ols(f, "any_ch", xs, ["coach_id", "season", "week"], "coach_id")
    out = {"n": r.n, "mean": r.mean_y, **{v: (r.b(v), r.se(v), r.p(v)) for v in xs}}
    for i, w in enumerate(tests or []):
        out[f"test_{i}"] = r.lincom(w)
    return out


def opponent_next_game(f: pl.DataFrame) -> dict:
    """Check 10 over whole games: any challenge on the own previous failure and the opponent's (its last challenge in
    that game failed), on coach-games whose previous challenge came in the immediately previous game (gap 1) and where
    the opponent challenged too; test own minus opponent."""
    g = f.filter((pl.col("gap") == 1) & pl.col("opp_prev_last_fail").is_not_null())
    return next_game(g, ["prev_fail", "opp_prev_last_fail"], [{"prev_fail": 1.0, "opp_prev_last_fail": -1.0}])


def lags(f: pl.DataFrame) -> list[dict]:
    """Any challenge on failures and successes 1 to 5 games back (baseline: no challenge then): failure, success and
    their difference per lag."""
    xs = [f"fail_{k}" for k in range(1, 6)] + [f"succ_{k}" for k in range(1, 6)]
    r = stats.ols(f, "any_ch", xs, ["coach_id", "season", "week"], "coach_id")
    return [{"lag": k, "n": r.n, "fail": (r.b(f"fail_{k}"), r.se(f"fail_{k}")), "succ": (r.b(f"succ_{k}"), r.se(f"succ_{k}")),
             "diff": r.lincom({f"fail_{k}": 1.0, f"succ_{k}": -1.0})} for k in range(1, 6)]


def by_gap(el: pl.DataFrame) -> dict:
    """The previous failure by games since the previous challenge (1, 2-3, 4 or more); gap levels also
    split by the call's correctness."""
    g = el.with_columns(*[((pl.col("gap") >= lo) & (pl.col("gap") <= hi)).cast(pl.Int64).alias(n) for n, lo, hi in (("g1", 1, 1), ("g23", 2, 3), ("g4", 4, 999))])
    g = g.with_columns(*[(pl.col("prev_fail") * pl.col(x)).alias(f"pf_{x}") for x in ("g1", "g23", "g4")])
    return lpm(g, ["pf_g1", "pf_g23", "pf_g4", "g23", "g4"])


# accuracy of the next challenges

def next_accuracy(ch_all: pl.DataFrame, tg: pl.DataFrame, pn: pl.DataFrame, seasons: list[str]) -> dict:
    """Success of challenges on the previous outcome, with call type, late, season and coach effects: all, first in the
    game, no coach effects, before and from 2023-24."""
    late = ((pl.col("period") == 4) & (pl.col("sec") <= 120)) | (pl.col("period") >= 5)
    nx = (ch_all.filter(pl.col("season").is_in(seasons)).join(tg.select("game_id", "team", "coach_id", "date", "seq"), on=["game_id", "team"], how="inner")
          .join(pn.select("game_id", "coach_id", "prev_won"), on=["game_id", "coach_id"], how="inner").filter(pl.col("prev_won").is_not_null())
          .sort(["coach_id", "date", "seq", "period", "sec"], descending=[False] * 4 + [True])
          .with_columns(pl.col("won").cast(pl.Int64).alias("y"), (~pl.col("prev_won")).cast(pl.Int64).alias("prev_fail"),
                        pl.when(pl.col("ctype").is_in(["foul", "oob", "gt_bi"])).then(pl.col("ctype")).otherwise(pl.lit("other")).alias("ct"),
                        late.cast(pl.Int64).alias("late"), pl.int_range(pl.len()).over("coach_id", "game_id").alias("k")))
    out = {"n": nx.height, "after_fail": float(nx.filter(pl.col("prev_fail") == 1)["y"].mean()), "after_success": float(nx.filter(pl.col("prev_fail") == 0)["y"].mean())}
    for lab, d, fe in (("all", nx, ["ct", "season", "coach_id"]), ("first_in_game", nx.filter(pl.col("k") == 0), ["ct", "season", "coach_id"]),
                       ("no_coach_effects", nx, ["ct", "season"]), ("before_2023_24", nx.filter(pl.col("season") < ERA2), ["ct", "season", "coach_id"]),
                       ("from_2023_24", nx.filter(pl.col("season") >= ERA2), ["ct", "season", "coach_id"])):
        r = stats.ols(d, "y", ["prev_fail", "late"], fe, "coach_id")
        out[lab] = (r.b("prev_fail"), r.se("prev_fail"), r.n)
    return out


# cost

def cost(hit_shift: tuple[float, float], fa_shift: tuple[float, float], post: pl.DataFrame, ftp: float, ppp: float, win_slope: float,
         teams: int = 30) -> dict:
    """Back-of-envelope cost of the post-failure restraint in the L2M window. post: post-failure trials (game_id,
    team, signal, kind, season). A corrected foul is worth 2 x FT% (the opponent loses two free throws), a corrected
    out-of-bounds call 2 x points per possession; win_slope converts points to wins."""
    tgs = post.select("game_id", "team").unique().height
    sig = post.filter(pl.col("signal"))
    noise = post.height - sig.height
    nk = dict(sig.group_by("kind").len().iter_rows())
    value = (nk.get("foul", 0) * 2 * ftp + nk.get("oob", 0) * 2 * ppp) / max(sig.height, 1)
    dh, se_h = hit_shift
    df, se_f = fa_shift
    per_sig, per_noise = sig.height / tgs, noise / tgs
    extra = -dh * per_sig
    per_season = tgs / post["season"].n_unique() / teams
    return {"team_games": tgs, "incorrect_per_tg": per_sig, "correct_per_tg": per_noise, "value": value,
            "extra_misses": extra, "extra_misses_ci": (-(dh - 1.96 * se_h) * per_sig, -(dh + 1.96 * se_h) * per_sig),
            "avoided_fa": -df * per_noise, "avoided_fa_ci": (-(df - 1.96 * se_f) * per_noise, -(df + 1.96 * se_f) * per_noise),
            "points": extra * value, "wins": extra * value * win_slope, "per_team_season_games": per_season,
            "points_per_team_season": per_season * extra * value, "wins_per_team_season": per_season * extra * value * win_slope}


def game_values(games: pl.DataFrame) -> dict[str, float]:
    """Points per possession (final points over possessions), free-throw percentage in the L2M window, and the win
    probability of a point at the 4th quarter's 2:00 (logit of the home win on the home margin, |margin| <= 6, slope at
    margin 0). games: game_id, sh, sa, poss, home_margin_200, ft_made, ft_att."""
    ppp = float((games["sh"] + games["sa"]).sum() / games["poss"].sum())
    ftp = float(games["ft_made"].sum() / games["ft_att"].sum())
    w = games.filter(pl.col("home_margin_200").abs() <= 6).drop_nulls("home_margin_200")
    b, _ = stats.logit(np.column_stack([np.ones(w.height), w["home_margin_200"].to_numpy().astype(float)]), (w["sh"] > w["sa"]).to_numpy().astype(float))
    p0 = 1 / (1 + np.exp(-b[0]))
    return {"ppp": ppp, "ftp": ftp, "win_slope": float(b[1] * p0 * (1 - p0)), "games_for_slope": w.height}
