"""Accuracy against frequency across coaches. numpy and scipy; polars for the data.

Accuracy: each challenge's success net of the season x call type x late cell mean; per coach (or team) the mean
residual with its binomial sampling variance; DerSimonian-Laird tau (sd of true effects, probability points) with its
Q-profile interval. Frequency: any challenge in a team-game, net of the season mean.
"""

import numpy as np
import polars as pl
from scipy.optimize import brentq
from scipy.stats import chi2
from scipy.stats import f as fdist

from nbachallenge import sdt


# samples

def challenge_sample(ch: pl.DataFrame, tg: pl.DataFrame, seasons: list[str]) -> pl.DataFrame:
    """Challenges with a head coach: y (won), ct (foul, oob, gt_bi, other), late, team, coach_id, p (cell mean)."""
    late = ((pl.col("period") == 4) & (pl.col("sec") <= 120)) | (pl.col("period") >= 5)
    c = (ch.filter(pl.col("season").is_in(seasons))
         .join(tg.select("game_id", pl.col("team").alias("challenger"), "coach_id", "date"), on=["game_id", "challenger"], how="inner")
         .filter(pl.col("coach_id").is_not_null() & pl.col("won").is_not_null())
         .with_columns(pl.col("won").cast(pl.Int64).alias("y"), pl.when(pl.col("ctype").is_in(["foul", "oob", "gt_bi"])).then(pl.col("ctype")).otherwise(pl.lit("other")).alias("ct"),
                       late.cast(pl.Int64).alias("late"), pl.col("challenger").alias("team")))
    return c.with_columns(pl.col("y").mean().over("season", "ct", "late").clip(0.02, 0.98).alias("p"))


def frequency_sample(ch: pl.DataFrame, tg: pl.DataFrame, seasons: list[str]) -> pl.DataFrame:
    """Team-games with a head coach: y = any challenge, p = the season mean."""
    n = ch.group_by("game_id", pl.col("challenger").alias("team")).agg(pl.len().alias("n"))
    f = (tg.filter(pl.col("coach_id").is_not_null() & pl.col("season").is_in(seasons)).join(n, on=["game_id", "team"], how="left")
         .with_columns((pl.col("n").fill_null(0) > 0).cast(pl.Int64).alias("y")))
    return f.with_columns(pl.col("y").mean().over("season").alias("p"))


# heterogeneity

def group_stats(d: pl.DataFrame, g: str, y: str = "y", p: str = "p") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per group (sorted): mean residual y - p, its sampling variance sum p(1-p) / n^2, and n."""
    a = d.group_by(g).agg((pl.col(y) - pl.col(p)).mean().alias("r"), (pl.col(p) * (1 - pl.col(p))).sum().alias("s"), pl.len().alias("n")).sort(g)
    return a["r"].to_numpy(), (a["s"] / a["n"] ** 2).to_numpy(), a["n"].to_numpy()


def qgen(y: np.ndarray, v: np.ndarray, t2: float) -> float:
    w = 1 / (v + t2)
    m = np.sum(w * y) / np.sum(w)
    return float(np.sum(w * (y - m) ** 2))


def _root(f, crit: float) -> float:  # noqa: ANN001
    """tau2 where the decreasing generalized Q statistic f equals crit (f(0) > crit)."""
    big = 1.0
    while f(big) > crit:
        big *= 10
    return float(brentq(lambda t: f(t) - crit, 0.0, big, xtol=1e-14))


def hetero(y: np.ndarray, v: np.ndarray) -> dict[str, float]:
    """Cochran's Q (and p), DerSimonian-Laird tau, its 95% Q-profile interval, I2."""
    k = len(y)
    w = 1 / v
    q = qgen(y, v, 0.0)
    tau2 = max(0.0, (q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)))
    lo_c, hi_c = chi2.ppf(0.975, k - 1), chi2.ppf(0.025, k - 1)
    lo = 0.0 if q <= lo_c else _root(lambda t: qgen(y, v, t), lo_c)
    hi = 0.0 if q <= hi_c else _root(lambda t: qgen(y, v, t), hi_c)
    return {"k": k, "q": q, "p": float(chi2.sf(q, k - 1)), "tau": float(np.sqrt(tau2)), "lo": float(np.sqrt(lo)), "hi": float(np.sqrt(hi)),
            "i2": max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0}


def meta_reg(y: np.ndarray, v: np.ndarray, x: np.ndarray) -> dict[str, float]:
    """Random-effects meta-regression y = a + b x: slope and se, residual Q (and p), method-of-moments residual tau with
    its Q-profile interval."""
    k = len(y)
    xm = np.column_stack([np.ones(k), x])

    def fit(t2: float) -> tuple[np.ndarray, float]:
        w = 1 / (v + t2)
        xtw = xm.T * w
        beta = np.linalg.solve(xtw @ xm, xtw @ y)
        return beta, float(np.sum(w * (y - xm @ beta) ** 2))
    _, qe = fit(0.0)
    w = 1 / v
    xtw = xm.T * w
    cc = np.sum(w) - np.trace(np.linalg.solve(xtw @ xm, (xm.T * w ** 2) @ xm))
    tau2 = max(0.0, (qe - (k - 2)) / cc)
    beta, _ = fit(tau2)
    cov = np.linalg.inv((xm.T / (v + tau2)) @ xm)
    lo_c, hi_c = chi2.ppf(0.975, k - 2), chi2.ppf(0.025, k - 2)
    lo = 0.0 if qe <= lo_c else _root(lambda t: fit(t)[1], lo_c)
    hi = 0.0 if qe <= hi_c else _root(lambda t: fit(t)[1], hi_c)
    return {"k": k, "slope": float(beta[1]), "se": float(np.sqrt(cov[1, 1])), "q": qe, "p": float(chi2.sf(qe, k - 2)),
            "tau": float(np.sqrt(tau2)), "lo": float(np.sqrt(lo)), "hi": float(np.sqrt(hi))}


def power_q(d: pl.DataFrame, g: str, p: str, taus: list[float], reps: int, rng: np.random.Generator) -> list[dict[str, float]]:
    """Rejection rate of the Q test at 5% when true group effects (probability points) have sd tau; each group keeps its
    actual number and mix of challenges (expected success p)."""
    _, codes = np.unique(d[g].cast(pl.String).to_numpy(), return_inverse=True)
    k = codes.max() + 1
    ph = d[p].to_numpy()
    n = np.bincount(codes, minlength=k)
    v = np.bincount(codes, weights=ph * (1 - ph), minlength=k) / n ** 2
    w = 1 / v
    crit = chi2.ppf(0.95, k - 1)
    out = []
    for tau in taus:
        rej = 0
        for _ in range(reps):
            pr = np.clip(ph + rng.normal(0, tau, k)[codes], 0.01, 0.99)
            r = np.bincount(codes, weights=(rng.random(len(ph)) < pr) - ph, minlength=k) / n
            yb = np.sum(w * r) / np.sum(w)
            rej += np.sum(w * (r - yb) ** 2) > crit
        out.append({"tau": tau, "reps": reps, "power": rej / reps})
    return out


def _wcorr(x: np.ndarray, z: np.ndarray, w: np.ndarray) -> float:
    xm, zm = np.average(x, weights=w), np.average(z, weights=w)
    return float(np.average((x - xm) * (z - zm), weights=w) / np.sqrt(np.average((x - xm) ** 2, weights=w) * np.average((z - zm) ** 2, weights=w)))


def _pairs(d: pl.DataFrame, resid: pl.Expr) -> pl.DataFrame:
    """Consecutive coach-season pairs of the mean of resid (computed on the rows, before grouping)."""
    return (d.with_columns(resid.alias("_res")).group_by("coach_id", "season").agg(pl.col("_res").mean().alias("r"), pl.len().alias("n")).sort("coach_id", "season")
            .with_columns(pl.col("r").shift(1).over("coach_id").alias("r_prev"), pl.col("season").shift(1).over("coach_id").alias("s_prev"),
                          pl.col("n").shift(1).over("coach_id").alias("n_prev"))
            .filter(pl.col("r_prev").is_not_null() & (pl.col("season").str.slice(0, 4).cast(pl.Int64) - pl.col("s_prev").str.slice(0, 4).cast(pl.Int64) == 1)))


def season_corr(d: pl.DataFrame, reps: int, rng: np.random.Generator) -> dict[str, float]:
    """Correlation of a coach's mean residual (y - p) in consecutive seasons, weighted by the smaller season count;
    bootstrap over coaches, each with all its pairs (pairs of one coach share seasons). Beside it the same correlation of
    the raw rate (p = 0) and of the rate net of season means only, and the median count over all coach-seasons and over
    the later season of the pairs."""
    a = _pairs(d, pl.col("y") - pl.col("p"))
    w = np.minimum(a["n"].to_numpy(), a["n_prev"].to_numpy()).astype(float)
    x, z = a["r_prev"].to_numpy(), a["r"].to_numpy()
    est = _wcorr(x, z, w)
    coach = a["coach_id"].to_numpy()
    groups = [np.flatnonzero(coach == c) for c in np.unique(coach)]
    bs = []
    for _ in range(reps):
        s = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        bs.append(_wcorr(x[s], z[s], w[s]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    out = {"pairs": a.height, "coaches": len(groups), "n_median": float(np.median(a["n"].to_numpy())), "corr": est, "lo": float(lo), "hi": float(hi)}
    for lab, resid in (("raw", pl.col("y").cast(pl.Float64)), ("season", pl.col("y") - pl.col("y").mean().over("season"))):
        b = _pairs(d, resid)
        out[f"corr_{lab}"] = _wcorr(b["r_prev"].to_numpy(), b["r"].to_numpy(), np.minimum(b["n"].to_numpy(), b["n_prev"].to_numpy()).astype(float))
    out["n_median_all_coach_seasons"] = float(d.group_by("coach_id", "season").len()["len"].median())
    return out


def at_threshold(c: pl.DataFrame, f: pl.DataFrame, reps: int, rng: np.random.Generator) -> dict:
    """Accuracy controlling for frequency (meta-regression; within frequency terciles; the
    within-coach slope across seasons with a coach bootstrap, and heterogeneity after adjusting by it)."""
    acc = (c.group_by("coach_id").agg((pl.col("y") - pl.col("p")).mean().alias("a"), (pl.col("p") * (1 - pl.col("p"))).sum().alias("s"), pl.len().alias("n"))
           .with_columns((pl.col("s") / pl.col("n") ** 2).alias("va")))
    fr = f.group_by("coach_id").agg((pl.col("y") - pl.col("p")).mean().alias("fr"))
    d = acc.join(fr, on="coach_id", how="inner").sort("coach_id")
    y, v, x = d["a"].to_numpy(), d["va"].to_numpy(), d["fr"].to_numpy()
    out: dict = {"coaches": d.height, "corr": float(np.corrcoef(y, x)[0, 1]), "meta": meta_reg(y, v, x)}
    q1, q2 = np.quantile(x, [1 / 3, 2 / 3])
    out["terciles"] = {lab: hetero(y[m], v[m]) for lab, m in (("low", x < q1), ("mid", (x >= q1) & (x < q2)), ("high", x >= q2))}
    cs = (c.group_by("coach_id", "season").agg((pl.col("y") - pl.col("p")).mean().alias("a"), pl.len().alias("n"))
          .join(f.group_by("coach_id", "season").agg((pl.col("y") - pl.col("p")).mean().alias("fr")), on=["coach_id", "season"], how="inner"))
    cs = cs.with_columns((pl.col("a") - (pl.col("a") * pl.col("n")).sum().over("coach_id") / pl.col("n").sum().over("coach_id")).alias("a_w"),
                         (pl.col("fr") - (pl.col("fr") * pl.col("n")).sum().over("coach_id") / pl.col("n").sum().over("coach_id")).alias("fr_w"))
    a_w, fr_w, n = cs["a_w"].to_numpy(), cs["fr_w"].to_numpy(), cs["n"].to_numpy().astype(float)
    b = float(np.sum(n * a_w * fr_w) / np.sum(n * fr_w ** 2))
    coaches = cs["coach_id"].to_numpy()
    uniq = np.unique(coaches)
    pos = {u: np.flatnonzero(coaches == u) for u in uniq}
    bs = []
    for _ in range(reps):
        idx = np.concatenate([pos[u] for u in uniq[rng.integers(0, len(uniq), len(uniq))]])
        bs.append(np.sum(n[idx] * a_w[idx] * fr_w[idx]) / np.sum(n[idx] * fr_w[idx] ** 2))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out["within"] = {"coach_seasons": cs.height, "slope": b, "lo": float(lo), "hi": float(hi)}
    out["adjusted"] = hetero(y - b * x, v)
    return out


# coach and team effects

def _dummy_matrix(df: pl.DataFrame, cols: list[str], extra: list[str]) -> np.ndarray:
    blocks = [np.ones((df.height, 1))]
    for c in cols:
        blocks.append(df.select(pl.col(c).cast(pl.String)).to_dummies(drop_first=True).to_numpy().astype(float))
    for c in extra:
        blocks.append(df.select(pl.col(c).cast(pl.Float64)).to_numpy())
    return np.column_stack(blocks)


def _ols(xm: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, int]:
    b, *_ = np.linalg.lstsq(xm, y, rcond=None)
    e = y - xm @ b
    return b, float(e @ e), len(y) - int(np.linalg.matrix_rank(xm))


def two_way(df: pl.DataFrame, y: str, cat_extra: list[str] | None = None, num_extra: list[str] | None = None) -> dict[str, float]:
    """Coach and team effects with season effects (and controls): F-tests (homoskedastic) of coach given team and team
    given coach, with degrees of freedom from the design's numerical rank (coaches who never moved and teams that kept
    one coach make coach and team dummies collinear); in-sample R2; out-of-sample R2 fitting on one half of each coach-team-season's games and testing on the
    other (both directions averaged)."""
    cat_extra, num_extra = cat_extra or [], num_extra or []
    df = df.drop_nulls([y, "coach", "team", "season", "half", *cat_extra, *num_extra])
    yv = df[y].cast(pl.Float64).to_numpy()
    specs = {"season": ["season"], "team": ["team", "season"], "coach": ["coach", "season"], "both": ["coach", "team", "season"]}
    sst = float(np.sum((yv - yv.mean()) ** 2))
    fits = {k: _ols(_dummy_matrix(df, v + cat_extra, num_extra), yv) for k, v in specs.items()}

    def ftest(small: str, big: str) -> tuple[float, int, float]:
        (_, s0, d0), (_, s1, d1) = fits[small], fits[big]
        q = d0 - d1
        if q == 0:  # the effects add nothing the other set does not span
            return float("nan"), 0, float("nan")
        f = ((s0 - s1) / q) / (s1 / d1)
        return f, q, float(fdist.sf(f, q, d1))
    fc, qc, pc = ftest("team", "both")
    ft, qt, pt = ftest("coach", "both")
    out = {"n": df.height, "f_coach": fc, "df_coach": qc, "p_coach": pc, "f_team": ft, "df_team": qt, "p_team": pt, "df_resid": fits["both"][2]}
    out |= {f"r2_{k}": 1 - v[1] / sst for k, v in fits.items()}
    half = df["half"].to_numpy()
    oos = {k: [] for k in specs}
    for h in (0, 1):
        a, b = df.filter(pl.Series(half == h)), df.filter(pl.Series(half != h))
        ya, yb = a[y].cast(pl.Float64).to_numpy(), b[y].cast(pl.Float64).to_numpy()
        for k, cols in specs.items():
            both = pl.concat([a, b])
            xm = _dummy_matrix(both, cols + cat_extra, num_extra)
            beta, *_ = np.linalg.lstsq(xm[: a.height], ya, rcond=None)
            pred = xm[a.height:] @ beta
            oos[k].append(1 - float(np.sum((yb - pred) ** 2)) / float(np.sum((yb - yb.mean()) ** 2)))
    out |= {f"oos_{k}": float(np.mean(v)) for k, v in oos.items()}
    return out


def coach_team_frames(pn: pl.DataFrame, ch_all: pl.DataFrame, tg: pl.DataFrame, seasons: list[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Inputs of two_way: coach-games (any_ch, n_ch) and challenges (y, ct: foul, oob or other, late), each
    with coach, team, season and half (alternate games within coach x team x season; a challenge takes its game's half)."""
    tgp = (pn.filter(pl.col("season").is_in(seasons))
           .with_columns((pl.col("n") > 0).cast(pl.Int64).alias("any_ch"), pl.col("n").cast(pl.Float64).alias("n_ch"), pl.col("coach_id").cast(pl.String).alias("coach"))
           .sort("coach_id", "team", "season", "date", "seq").with_columns((pl.int_range(pl.len()).over("coach_id", "team", "season") % 2).alias("half")))
    cl = (ch_all.join(tg.select("game_id", "team", "coach_id", "date", "seq"), on=["game_id", "team"], how="inner")
          .filter(pl.col("coach_id").is_not_null() & pl.col("season").is_in(seasons))
          .with_columns(pl.col("won").cast(pl.Float64).alias("y"), pl.col("coach_id").cast(pl.String).alias("coach"),
                        pl.when(pl.col("ctype").is_in(["foul", "oob"])).then(pl.col("ctype")).otherwise(pl.lit("other")).alias("ct"),
                        (((pl.col("period") == 4) & (pl.col("sec") <= 120)) | (pl.col("period") >= 5)).cast(pl.Int64).alias("late"))
          .sort(["coach_id", "team", "season", "date", "seq", "period", "sec"], descending=[False] * 6 + [True]))
    # held-out games, not challenges: a challenge takes its coach-game's half
    cl = cl.join(tgp.select("game_id", "team", "half"), on=["game_id", "team"], how="left")
    return tgp, cl


# the model-free slope

def split_slope(g: np.ndarray, ch: np.ndarray, miss: np.ndarray, ech: np.ndarray, emiss: np.ndarray, rng: np.random.Generator) -> float:
    """One random split within coaches: weighted slope of the miss residual (one half) on the challenge residual (the
    other), averaged over both assignments of the halves."""
    half = rng.random(len(g)) < 0.5
    out = []
    G = g.max() + 1
    for a in (half, ~half):
        b = ~a
        na, nb = np.bincount(g[a], minlength=G), np.bincount(g[b], minlength=G)
        ok = (na > 0) & (nb > 0)
        x = np.bincount(g[a], weights=ch[a] - ech[a], minlength=G)[ok] / na[ok]
        y = np.bincount(g[b], weights=miss[b] - emiss[b], minlength=G)[ok] / nb[ok]
        w = np.minimum(na, nb)[ok].astype(float)
        xm, ym = np.average(x, weights=w), np.average(y, weights=w)
        out.append(np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2))
    return float(np.mean(out))


def model_free(el: pl.DataFrame, splits: int, boots: int, rng: np.random.Generator, bench_reps: int, th: np.ndarray | None = None) -> dict:
    """Slope of the miss rate on the challenge rate across coaches (split halves, cell-mean residuals), its coach
    bootstrap (a new split each draw), the same-sample slope, and benchmarks simulated from the hierarchical model
    (observed incorrect calls kept, decisions redrawn): A as fitted, B thresholds only, C sd of d' 0.3, D sd of d' 0.3
    with correlation +0.6 between d' and c."""
    el = el.with_columns((pl.col("signal") & ~pl.col("challenged")).alias("miss"), (pl.col("period") >= 5).alias("ot"))
    el = el.with_columns(pl.col("challenged").cast(pl.Float64).mean().over("season", "kind", "ot").alias("ech"),
                         pl.col("miss").cast(pl.Float64).mean().over("season", "kind", "ot").alias("emiss"))
    _, g = np.unique(el["coach_id"].cast(pl.String).to_numpy(), return_inverse=True)
    ch, miss = el["challenged"].cast(pl.Float64).to_numpy(), el["miss"].cast(pl.Float64).to_numpy()
    ech, emiss = el["ech"].to_numpy(), el["emiss"].to_numpy()
    n = np.bincount(g)
    cr, mr = np.bincount(g, weights=ch - ech) / n, np.bincount(g, weights=miss - emiss) / n
    w = n.astype(float)
    same = float(np.sum(w * (cr - np.average(cr, weights=w)) * (mr - np.average(mr, weights=w))) / np.sum(w * (cr - np.average(cr, weights=w)) ** 2))
    est = float(np.mean([split_slope(g, ch, miss, ech, emiss, rng) for _ in range(splits)]))
    idx = {k: np.flatnonzero(g == k) for k in range(g.max() + 1)}
    bs = []
    for _ in range(boots):
        pick = rng.integers(0, len(idx), len(idx))
        rows = np.concatenate([idx[k] for k in pick])
        newg = np.concatenate([np.full(len(idx[k]), j) for j, k in enumerate(pick)])
        bs.append(split_slope(newg, ch[rows], miss[rows], ech[rows], emiss[rows], rng))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out: dict = {"opportunities": len(g), "coaches": int(g.max() + 1), "challenge_rate": float(ch.mean()), "miss_rate": float(miss.mean()),
                 "same_sample": same, "slope": est, "lo": float(lo), "hi": float(hi)}
    m = sdt.model(el)
    th = m.fit()[0] if th is None else th
    mu_d, mu_c, sd, sc, rho, delta, beta = m.unpack(th)
    sig = m.s > 0
    base_d, base_c = mu_d + m.xd @ delta, mu_c + m.xc @ beta
    bench = {}
    for lab, sdd, scc, r in (("A", sd, sc, rho), ("B", 0.0, sc, 0.0), ("C", 0.3, sc, 0.0), ("D", 0.3, sc, 0.6)):
        sims = []
        for _ in range(bench_reps):
            z1, z2 = rng.standard_normal(m.G), rng.standard_normal(m.G)
            ud, uc = sdd * z1, scc * (r * z1 + np.sqrt(1 - r ** 2) * z2)
            dd, cc = base_d + ud[m.g], base_c + uc[m.g]
            p = sdt.norm.cdf(np.where(sig, dd / 2 - cc, -dd / 2 - cc))
            chs = (rng.random(len(p)) < p).astype(float)
            sims.append(split_slope(m.g, chs, (sig & (chs == 0)).astype(float), ech, emiss, rng))
        s = np.array(sims)
        bench[lab] = {"mean": float(s.mean()), "lo": float(np.percentile(s, 2.5)), "hi": float(np.percentile(s, 97.5)), "share_ge_obs": float(np.mean(s >= est))}
    out["bench"] = bench
    return out
