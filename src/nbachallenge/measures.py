"""What the success rate measures.

- Split halves: each coach's games are split at random in two; a measure from one half is correlated across coaches
  with another measure from the other half, so the two share no games and no noise. Averaged over splits, with a null
  that permutes the coaches of one side.
- The success rate in the window's signal-detection model: success = pi1 H / (pi1 H + pi0 F), H = Phi(D/2 - C),
  F = Phi(-D/2 - C); its SD across coaches when only the threshold C or only skill D varies.
- The season-to-season correlation of success rates a given SD across coaches would produce with given numbers of
  challenges per coach-season (binomial noise), weighted as in accuracy.season_corr.
"""

import numpy as np
import polars as pl
from scipy.stats import norm, rankdata

from nbachallenge.accuracy import _wcorr

NQ = 81


def halves(keys: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
    """A random half (0 or 1) for each game of each coach: half of a coach's games in each, the odd one in half 1."""
    k = keys.select("coach_id", "game_id").unique().sort("coach_id", "game_id")
    k = k.with_columns(pl.Series("_u", rng.random(k.height)))
    k = k.with_columns(pl.col("_u").rank("ordinal").over("coach_id").alias("_r"), pl.len().over("coach_id").alias("_n"))
    return k.select("coach_id", "game_id", (pl.col("_r") > pl.col("_n") // 2).cast(pl.Int64).alias("half"))


def _half_means(df: pl.DataFrame, col: str, h: pl.DataFrame, min_n: int) -> pl.DataFrame:
    return (df.join(h, on=["coach_id", "game_id"], how="inner").group_by("coach_id", "half")
            .agg(pl.col(col).cast(pl.Float64).mean().alias("m"), pl.len().alias("n")).filter(pl.col("n") >= min_n))


def _corr(a: np.ndarray, b: np.ndarray, rank: bool = False) -> float:
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if rank:
        a, b = rankdata(a), rankdata(b)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _aligned(m: pl.DataFrame, coaches: np.ndarray, half: int) -> np.ndarray:
    d = dict(m.filter(pl.col("half") == half).select("coach_id", "m").iter_rows())
    return np.array([d.get(c, np.nan) for c in coaches], dtype=float)


def split_corr(x: pl.DataFrame, xcol: str, y: pl.DataFrame, ycol: str, splits: int, perms: int, rng: np.random.Generator,
               min_x: int = 1, min_y: int = 1, rank: bool = False) -> dict[str, float]:
    """Correlation (rank correlation with rank=True) across coaches of x's mean in one half of their games with y's mean in the other (both directions
    averaged), averaged over random splits. Null: the same permutation of y's coaches applied in every split, averaged
    the same way (two-sided p). x, y: coach_id, game_id and the column."""
    keys = pl.concat([x.select("coach_id", "game_id"), y.select("coach_id", "game_id")]).unique()
    coaches = np.array(sorted(keys["coach_id"].unique().to_list()))
    pis = [rng.permutation(len(coaches)) for _ in range(perms)]
    rs, ns, nulls = [], [], np.zeros(perms)
    for _ in range(splits):
        h = halves(keys, rng)
        xm, ym = _half_means(x, xcol, h, min_x), _half_means(y, ycol, h, min_y)
        x0, x1, y0, y1 = (_aligned(xm, coaches, 0), _aligned(xm, coaches, 1), _aligned(ym, coaches, 0), _aligned(ym, coaches, 1))
        rs.append(np.nanmean([_corr(x0, y1, rank), _corr(x1, y0, rank)]))
        ns.append(np.mean([np.sum(~np.isnan(x0) & ~np.isnan(y1)), np.sum(~np.isnan(x1) & ~np.isnan(y0))]))
        for k, pi in enumerate(pis):
            nulls[k] += np.nanmean([_corr(x0, y1[pi], rank), _corr(x1, y0[pi], rank)]) / splits
    r = float(np.mean(rs))
    return {"r": r, "p": float(np.mean(np.abs(nulls) >= abs(r))), "null_95": float(np.quantile(np.abs(nulls), 0.95)), "coaches": float(np.median(ns))}


def success_rate(D: float | np.ndarray, C: float | np.ndarray, pi1: float) -> np.ndarray:
    H, F = norm.cdf(np.asarray(D) / 2 - C), norm.cdf(-np.asarray(D) / 2 - C)
    return pi1 * H / (pi1 * H + (1 - pi1) * F)


def success_sd(D: float, C: float, pi1: float, sd: float, which: str) -> float:
    """SD across coaches of the success rate when only the threshold ("threshold") or only skill ("skill") varies."""
    if which not in ("threshold", "skill"):
        raise ValueError(f"which must be 'threshold' or 'skill', not {which!r}")
    if sd == 0:
        return 0.0
    z, w = np.polynomial.hermite_e.hermegauss(NQ)
    w = w / w.sum()
    s = success_rate(D, C + sd * z, pi1) if which == "threshold" else success_rate(D + sd * z, C, pi1)
    m = (w * s).sum()
    return float(np.sqrt((w * (s - m) ** 2).sum()))


def sim_season_corr(n_prev: np.ndarray, n_now: np.ndarray, p: float, tau: float, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Weighted correlations of success residuals in consecutive seasons over `reps` simulations: each pair is a coach
    with success probability p + tau z (clipped to 0.01-0.99) and binomial outcomes on the given numbers of challenges."""
    w = np.minimum(n_prev, n_now).astype(float)
    out = np.empty(reps)
    for r in range(reps):
        q = np.clip(p + tau * rng.standard_normal(len(n_prev)), 0.01, 0.99)
        a = rng.binomial(n_prev, q) / n_prev - p
        b = rng.binomial(n_now, q) / n_now - p
        out[r] = _wcorr(a, b, w)
    return out
