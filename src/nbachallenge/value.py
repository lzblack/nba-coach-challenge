"""What thresholds and skill are worth.

In the thresholds-as-choices model a coach challenges when the likelihood ratio of an incorrect call
exceeds exp(log beta). A risk-neutral coach who gains G points from a corrected call and loses L points with a failed
challenge sets log beta = log((pi0 / pi1) L / G), pi1 = the share of incorrect calls in the trial's cell, so a fitted
log beta implies L = G exp(log beta) pi1 / pi0. With evidence N(+-D/2, 1), the coach challenges when the evidence
exceeds log beta / D, and P(challenge) = Phi(s D/2 - log beta / D), s = +1 / -1 for an incorrect / correct call.

Values are sums over the trials given (divide by team-seasons for per-team-season figures). Coach differences are
compared like with like: the SD across coaches of the value a coach would get on the same trials, when only the
threshold (log beta + u_b, u_b ~ N(0, sd_b)) or only skill (D + u_d, u_d ~ N(0, sd_d), log beta held, so the
criterion re-optimises) varies.
"""

import numpy as np
import polars as pl
from scipy.optimize import brentq
from scipy.stats import norm

from nbachallenge import stats

NQ = 21  # probabilists' Gauss-Hermite nodes for the coach distribution
D_FLOOR = 0.05  # a skill draw below this is treated as (almost) no discrimination


def _nodes(nq: int = NQ) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.hermite_e.hermegauss(nq)
    return x, w / w.sum()


def p_challenge(s: np.ndarray, D: np.ndarray, logb: np.ndarray, sd_b: float = 0.0) -> np.ndarray:
    """P(challenge) per trial, integrated over coaches' log-threshold effects N(0, sd_b) (closed form)."""
    return norm.cdf((s * D / 2 - logb / D) / np.sqrt(1 + sd_b ** 2 / D ** 2))


def implied_cost(G: np.ndarray, logb: np.ndarray, odds0: np.ndarray) -> np.ndarray:
    """The cost of a failed challenge (points) that makes log beta optimal; odds0 = pi0 / pi1."""
    return G * np.exp(logb) / odds0


def optimal_logb(G: np.ndarray, L: float | np.ndarray, odds0: np.ndarray) -> np.ndarray:
    return np.log(odds0 * L / G)


def net_value(s: np.ndarray, D: np.ndarray, logb: np.ndarray, G: np.ndarray, L: float | np.ndarray, sd_b: float = 0.0) -> float:
    """Points from corrected calls minus the cost of failed challenges, summed over the trials."""
    p = p_challenge(s, D, logb, sd_b)
    inc = s > 0
    cost = np.broadcast_to(L, p.shape)
    return float((p[inc] * G[inc]).sum() - (p[~inc] * cost[~inc]).sum())


def coach_value_sd(s: np.ndarray, D: np.ndarray, logb: np.ndarray, G: np.ndarray, L: float | np.ndarray, sd: float, which: str,
                   nq: int = NQ) -> float:
    """SD across coaches of net_value when only the threshold ("threshold") or only skill ("skill") varies by sd."""
    if which not in ("threshold", "skill"):
        raise ValueError(f"which must be 'threshold' or 'skill', not {which!r}")
    if sd == 0:
        return 0.0
    x, w = _nodes(nq)
    if which == "threshold":
        vals = np.array([net_value(s, D, logb + sd * xi, G, L) for xi in x])
    else:
        vals = np.array([net_value(s, np.maximum(D + sd * xi, D_FLOOR), logb, G, L) for xi in x])
    m = (w * vals).sum()
    return float(np.sqrt(max((w * (vals - m) ** 2).sum(), 0.0)))


def break_even_sd(s: np.ndarray, D: np.ndarray, logb: np.ndarray, G: np.ndarray, L: float | np.ndarray, target: float, hi: float = 1.0) -> float:
    """The SD of skill at which coach_value_sd(..., "skill") equals target."""
    f = lambda sd: coach_value_sd(s, D, logb, G, L, sd, "skill") - target  # noqa: E731
    while f(hi) < 0:
        hi *= 2
        if hi > 64:
            raise ValueError("no break-even SD of skill below 64")
    return float(brentq(f, 1e-9, hi, xtol=1e-12))


def base_rates(t: pl.DataFrame) -> np.ndarray:
    """pi1 per trial: the share of incorrect calls in its season x kind cell."""
    return t.select(pl.col("signal").cast(pl.Float64).mean().over("season", "kind"))["signal"].to_numpy()


def call_values(t: pl.DataFrame, ftp: float, ppp: float, possession: bool = False) -> np.ndarray:
    """Points of a corrected call: a foul 2 x FT% (plus a possession, ppp, with possession=True), an out-of-bounds
    call 2 x ppp."""
    foul = 2 * ftp + (ppp if possession else 0.0)
    return np.where(t["kind"].to_numpy() == "oob", 2 * ppp, foul)


def option_value(t: pl.DataFrame) -> pl.Series:
    """Check 22: per trial, the sum of the expected net values e of the later trials of the same team in the same game
    (the value of still holding the challenge, at the observed policy; an upper bound, since one challenge covers at
    most one of them). t: game_id, team, period, clock_sec, e; returned in t's row order."""
    k = t.with_row_index("_r").with_columns((pl.col("period") * 1000 - pl.col("clock_sec")).alias("_k"))
    later = (k.join(k.select("game_id", "team", pl.col("_k").alias("_k2"), pl.col("e").alias("_e2")), on=["game_id", "team"], how="left")
             .filter(pl.col("_k2") > pl.col("_k")).group_by("_r").agg(pl.col("_e2").sum().alias("ov")))
    return k.join(later, on="_r", how="left").sort("_r")["ov"].fill_null(0.0).rename("option_value")


def timeout_win(df: pl.DataFrame) -> tuple[float, float, int]:
    """Check 22: the home team's win on its timeouts held minus the visitors' at the 4th's 2:00 (to_diff), with
    fixed effects of the home margin at 2:00 (m200); one row per game, robust standard errors. An association: teams
    spend timeouts when in trouble. Returns the coefficient, its standard error and the games used."""
    f = stats.ols(df, "home_win", ["to_diff"], ["m200"], "game_id")
    return f.b("to_diff"), f.se("to_diff"), f.n


def timeout_points(df: pl.DataFrame, within: int = 10) -> tuple[float, float, int]:
    """Check 22, beside timeout_win: a timeout in points of margin from one logit of the home win on the margin at the 4th's
    2:00 (margin) and the difference in timeouts held (to_diff), games with a margin of at most `within`: the ratio of the
    two coefficients, its delta-method standard error from the robust covariance, and the games used. Unlike games with a
    report, this sample does not depend on the score after 2:00."""
    w = df.filter(pl.col("margin").abs() <= within)
    x = np.column_stack([np.ones(w.height), w["to_diff"].to_numpy().astype(float), w["margin"].to_numpy().astype(float)])
    y = w["home_win"].to_numpy().astype(float)
    b, bread = stats.logit(x, y)
    u = x * (y - 1 / (1 + np.exp(-(x @ b))))[:, None]
    g = np.array([0.0, 1 / b[2], -b[1] / b[2] ** 2])
    return float(b[1] / b[2]), float(np.sqrt(g @ bread @ (u.T @ u) @ bread @ g)), w.height
