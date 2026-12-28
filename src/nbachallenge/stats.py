"""Least squares with fixed effects and the full cluster-robust covariance (CR1: m/(m-1) (n-1)/(n-k), k the design's
rank, as statsmodels' cluster default), linear combinations with normal p-values, and the
logit (Newton-Raphson). numpy; polars for the data."""

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import polars as pl


@dataclass
class Fit:
    names: list[str]
    coef: np.ndarray
    cov: np.ndarray
    n: int
    clusters: int
    mean_y: float

    def b(self, name: str) -> float:
        return float(self.coef[self.names.index(name)])

    def se(self, name: str) -> float:
        i = self.names.index(name)
        return float(np.sqrt(self.cov[i, i]))

    def lincom(self, w: dict[str, float]) -> tuple[float, float, float]:
        """Estimate, se and two-sided normal p of sum w[name] * coef[name]."""
        a = np.zeros(len(self.names))
        for k, v in w.items():
            a[self.names.index(k)] = v
        est, se = float(a @ self.coef), float(np.sqrt(a @ self.cov @ a))
        return est, se, 2 * (1 - NormalDist().cdf(abs(est / se))) if se > 0 else float("nan")

    def p(self, name: str) -> float:
        return self.lincom({name: 1.0})[2]


def ols(df: pl.DataFrame, y: str, xs: list[str], fe: list[str], cluster: str) -> Fit:
    """OLS of y on xs, an intercept and dummies of each fixed-effect column, rows without nulls in any of them; the
    covariance of the xs' coefficients clustered by `cluster`."""
    d = df.drop_nulls([y, *xs, *fe, cluster])
    blocks = [np.ones((d.height, 1)), d.select(xs).cast(pl.Float64).to_numpy()]
    for f in fe:
        blocks.append(d.select(pl.col(f).cast(pl.String)).to_dummies(drop_first=True).to_numpy().astype(float))
    x = np.column_stack(blocks)
    yv = d[y].cast(pl.Float64).to_numpy()
    _, idx = np.unique(d[cluster].cast(pl.String).to_numpy(), return_inverse=True)
    xtx_inv = np.linalg.pinv(x.T @ x)
    b = xtx_inv @ x.T @ yv
    e = yv - x @ b
    m = int(idx.max()) + 1
    scores = np.zeros((m, x.shape[1]))
    np.add.at(scores, idx, x * e[:, None])
    n, k = x.shape[0], int(np.linalg.matrix_rank(x))
    v = xtx_inv @ (scores.T @ scores) @ xtx_inv * (m / (m - 1)) * ((n - 1) / (n - k))
    sel = slice(1, 1 + len(xs))
    return Fit(list(xs), b[sel], v[sel, sel], n, m, float(yv.mean()))


def logit(x: np.ndarray, y: np.ndarray, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Maximum-likelihood logit coefficients and their (model) covariance."""
    b = np.zeros(x.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(x @ b)))
        h = (x.T * (p * (1 - p))) @ x
        step = np.linalg.solve(h, x.T @ (y - p))
        b = b + step
        if np.max(np.abs(step)) < 1e-12:
            break
    p = 1 / (1 + np.exp(-(x @ b)))
    return b, np.linalg.inv((x.T * (p * (1 - p))) @ x)
