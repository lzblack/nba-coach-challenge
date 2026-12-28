"""Signal detection of coaches' challenges: rates with a coach-cluster bootstrap, the hierarchical model with its
variants, and the power simulation. numpy and scipy; polars for the data.

Hierarchical model (probit, coach effects bivariate normal, maximum likelihood with Gauss-Hermite quadrature):
    evidence ~ N(-D/2, 1) on a correct call, N(+D/2, r) on an incorrect one (r = 1: equal variances);
    the coach challenges when the evidence exceeds C, so
    P(challenge) = Phi((s * D/2 - C) / sigma),  s = +1 / -1 and sigma = r / 1 for an incorrect / correct call,
    D = mu_d + Xd delta + u_d,  C = mu_c + Xc beta + u_c,  (u_d, u_c) ~ N(0; sd_d, sd_c, rho).
Parameters theta = [mu_d, mu_c, log sd_d, log sd_c, atanh rho, delta..., beta...]. With threshold="choice" (Chan, Gentzkow and Yu 2022) the coach sets C = (mu_b + Xc beta + u_b) / D, the optimal criterion for a likelihood-ratio
threshold exp(mu_b + ...): the second coach effect is the log threshold, so its spread is the spread of the cost of a
failed challenge relative to the value of a corrected call (sd_c then stands for sd of log beta).
"""

from dataclasses import dataclass, field

import numpy as np
import polars as pl
from scipy.optimize import brentq, minimize
from scipy.special import log_ndtr, logsumexp
from scipy.stats import chi2, norm

NQ = 15  # Gauss-Hermite nodes per dimension
LOG_TINY = float(np.log(1e-4))  # a standard deviation fixed at zero (boundary of the likelihood-ratio tests)
LOG_2PI = float(np.log(2 * np.pi))


# rates

def rates(h: int, m: int, fa: int, cr: int) -> dict[str, float]:
    """Hit and false-alarm rates; d' and c with the log-linear correction (0.5 added to each cell)."""
    hr, fr = h / max(h + m, 1), fa / max(fa + cr, 1)
    hc, fc = (h + 0.5) / (h + m + 1), (fa + 0.5) / (fa + cr + 1)
    return {"H": hr, "F": fr, "d": float(norm.ppf(hc) - norm.ppf(fc)), "c": float(-(norm.ppf(hc) + norm.ppf(fc)) / 2)}


def cells(tr: pl.DataFrame) -> tuple[int, int, int, int]:
    s, c = tr["signal"], tr["challenged"]
    return int((s & c).sum()), int((s & ~c).sum()), int((~s & c).sum()), int((~s & ~c).sum())


def rate_table(tr: pl.DataFrame, by: str) -> pl.DataFrame:
    rows = []
    for (k,), g in tr.group_by([by], maintain_order=True):
        h, m, fa, cr = cells(g)
        rows.append({by: k, "hit": h, "miss": m, "fa": fa, "cr": cr, "coaches": g["coach_id"].n_unique()} | rates(h, m, fa, cr))
    return pl.DataFrame(rows).sort(by)


def boot_diff(tr: pl.DataFrame, a: str, b: str, reps: int, rng: np.random.Generator, by: str = "prev") -> dict[str, tuple[float, float, float]]:
    """(by == a) minus (by == b) in H, F, d', c: estimate and 95% coach-cluster bootstrap interval."""
    def stat(x: pl.DataFrame) -> dict[str, float]:
        ra, rb = rates(*cells(x.filter(pl.col(by) == a))), rates(*cells(x.filter(pl.col(by) == b)))
        return {k: ra[k] - rb[k] for k in ("H", "F", "d", "c")}
    est = stat(tr)
    parts = tr.partition_by("coach_id", as_dict=True)
    keys = list(parts)
    draws: dict[str, list[float]] = {k: [] for k in est}
    for _ in range(reps):
        pick = rng.integers(0, len(keys), len(keys))
        s = stat(pl.concat([parts[keys[i]] for i in pick]))
        for k in est:
            draws[k].append(s[k])
    return {k: (est[k], *(float(v) for v in np.nanpercentile(draws[k], [2.5, 97.5]))) for k in est}


# the hierarchical model

@dataclass
class Model:
    y: np.ndarray  # challenged (bool)
    s: np.ndarray  # +1 incorrect call, -1 correct call
    g: np.ndarray  # coach index 0..G-1
    xd: np.ndarray  # d' shifters (T x kd)
    xc: np.ndarray  # criterion shifters (T x kc)
    dnames: list[str]
    cnames: list[str]
    ratio: float = 1.0  # sd of the evidence on incorrect calls relative to correct ones
    threshold: str = "criterion"  # or "choice"
    nq: int = NQ
    z: np.ndarray = field(init=False)
    lw: np.ndarray = field(init=False)
    sig: np.ndarray = field(init=False)
    onehot: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        x, w = np.polynomial.hermite.hermgauss(self.nq)
        x1, x2 = np.meshgrid(x, x, indexing="ij")
        self.z = np.sqrt(2) * np.column_stack([x1.ravel(), x2.ravel()])
        self.lw = np.log(np.outer(w, w).ravel() / np.pi)
        self.sig = np.where(self.s > 0, self.ratio, 1.0)
        self.G = int(self.g.max()) + 1
        self.onehot = np.zeros((self.G, len(self.g)))
        self.onehot[self.g, np.arange(len(self.g))] = 1.0
        self.names = ["mu_d", "mu_c", "log_sd_d", "log_sd_c", "atanh_rho"] + [f"d:{n}" for n in self.dnames] + [f"c:{n}" for n in self.cnames]

    @property
    def k(self) -> int:
        return 5 + self.xd.shape[1] + self.xc.shape[1]

    def unpack(self, th: np.ndarray) -> tuple:
        kd = self.xd.shape[1]
        return th[0], th[1], np.exp(th[2]), np.exp(th[3]), np.tanh(th[4]), th[5:5 + kd], th[5 + kd:]

    def nodes(self, th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, _, sd, sc, rho, _, _ = self.unpack(th)
        return sd * self.z[:, 0], sc * (rho * self.z[:, 0] + np.sqrt(1 - rho ** 2) * self.z[:, 1])

    def index(self, th: np.ndarray) -> np.ndarray:
        """T x Q linear index of P(challenge) at each node."""
        mu_d, mu_c, _, _, _, delta, beta = self.unpack(th)
        ud, uc = self.nodes(th)
        dd = (mu_d + self.xd @ delta)[:, None] + ud[None, :]
        cc = (mu_c + self.xc @ beta)[:, None] + uc[None, :]
        if self.threshold == "choice":
            cc = cc / dd
        return (self.s[:, None] * dd / 2 - cc) / self.sig[:, None]

    def coach_loglik(self, th: np.ndarray) -> np.ndarray:
        idx = self.index(th)
        lp = np.where(self.y[:, None], log_ndtr(idx), log_ndtr(-idx))
        return self.onehot @ lp

    def nll(self, th: np.ndarray) -> float:
        return -float(np.sum(logsumexp(self.coach_loglik(th) + self.lw[None, :], axis=1)))

    def nll_grad(self, th: np.ndarray) -> tuple[float, np.ndarray]:
        """Negative log-likelihood and its gradient (analytic for threshold="criterion")."""
        if self.threshold != "criterion":
            return self.nll(th), _numgrad(self.nll, th)
        mu_d, mu_c, sd, sc, rho, delta, beta = self.unpack(th)
        ud, uc = self.nodes(th)
        idx = self.index(th)
        lpos, lneg = log_ndtr(idx), log_ndtr(-idx)
        lp = np.where(self.y[:, None], lpos, lneg)
        ll = self.onehot @ lp + self.lw[None, :]
        lse = logsumexp(ll, axis=1)
        w = np.exp(ll - lse[:, None])  # posterior node weights per coach (G x Q)
        logphi = -idx ** 2 / 2 - LOG_2PI / 2
        with np.errstate(over="ignore", invalid="ignore"):  # extreme line-search steps; the value is then inf and rejected
            gi = np.where(self.y[:, None], np.exp(logphi - lpos), -np.exp(logphi - lneg))  # d log P / d index (T x Q)
        wg = w[self.g] * gi  # T x Q
        h = wg.sum(axis=1)  # for derivatives that do not depend on the node
        a_d = self.s / (2 * self.sig)  # d index / d D
        a_c = -1.0 / self.sig  # d index / d C
        z1, z2 = self.z[:, 0], self.z[:, 1]
        q = np.sqrt(1 - rho ** 2)
        grad = np.empty(self.k)
        grad[0] = h @ a_d
        grad[1] = h @ a_c
        grad[2] = (wg @ (sd * z1)) @ a_d
        grad[3] = (wg @ uc) @ a_c
        drho = sc * (z1 - rho / q * z2) * (1 - rho ** 2)
        grad[4] = (wg @ drho) @ a_c
        kd = self.xd.shape[1]
        grad[5:5 + kd] = self.xd.T @ (h * a_d)
        grad[5 + kd:] = self.xc.T @ (h * a_c)
        return -float(lse.sum()), -grad

    def start(self) -> np.ndarray:
        th = np.zeros(self.k)
        th[0], th[1], th[2], th[3] = 1.5, 1.5, np.log(0.2), np.log(0.2)
        return th

    def fit(self, th0: np.ndarray | None = None, fixed: dict[int, float] | None = None) -> tuple[np.ndarray, float]:
        th0 = self.start() if th0 is None else th0.copy()
        fixed = fixed or {}
        free = [i for i in range(len(th0)) if i not in fixed]
        for i, v in fixed.items():
            th0[i] = v

        def f(x: np.ndarray) -> tuple[float, np.ndarray]:
            th = th0.copy()
            th[free] = x
            v, gr = self.nll_grad(th)
            return v, gr[free]
        r = minimize(f, th0[free], jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        th = th0.copy()
        th[free] = r.x
        return th, float(r.fun)

    def posterior(self, th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Empirical-Bayes posterior means of each coach's (u_d, u_c)."""
        ll = self.coach_loglik(th) + self.lw[None, :]
        w = np.exp(ll - logsumexp(ll, axis=1, keepdims=True))
        ud, uc = self.nodes(th)
        return w @ ud, w @ uc

    def simulate(self, th: np.ndarray, rng: np.random.Generator) -> "Model":
        """The same trials (signals, covariates, coaches) with challenges drawn from the model at th."""
        mu_d, mu_c, sd, sc, rho, delta, beta = self.unpack(th)
        e = rng.standard_normal((self.G, 2))
        ud = sd * e[:, 0]
        uc = sc * (rho * e[:, 0] + np.sqrt(1 - rho ** 2) * e[:, 1])
        dd = mu_d + self.xd @ delta + ud[self.g]
        cc = mu_c + self.xc @ beta + uc[self.g]
        if self.threshold == "choice":
            cc = cc / dd
        p = norm.cdf((self.s * dd / 2 - cc) / self.sig)
        return Model(rng.random(len(p)) < p, self.s, self.g, self.xd, self.xc, self.dnames, self.cnames, self.ratio, self.threshold, self.nq)


def _numgrad(f, th: np.ndarray, eps: float = 1e-6) -> np.ndarray:  # noqa: ANN001
    out = np.empty_like(th)
    for i in range(len(th)):
        e = np.zeros_like(th)
        e[i] = eps
        out[i] = (f(th + e) - f(th - e)) / (2 * eps)
    return out


def dummies(df: pl.DataFrame, col: str, ref: str | None = None) -> tuple[np.ndarray, list[str]]:
    """Indicator columns of col's levels except the reference (the first level unless given)."""
    levels = sorted(df[col].cast(pl.String).unique().to_list())
    ref = levels[0] if ref is None else ref
    keep = [v for v in levels if v != ref]
    x = np.column_stack([(df[col].cast(pl.String) == v).cast(pl.Float64).to_numpy() for v in keep]) if keep else np.zeros((df.height, 0))
    return x, [f"{col}={v}" for v in keep]


def model(df: pl.DataFrame, d_cols: list[str] | None = None, c_cols: list[str] | None = None, d_dummies: list[str] | None = None,
          c_dummies: list[str] | None = None, ratio: float = 1.0, threshold: str = "criterion", nq: int = NQ) -> Model:
    """The model on trials df (challenged, signal, coach_id, season, kind, period). Default: season, oob and
    overtime shift the criterion; oob shifts d'. d_cols / c_cols: further numeric shifters; d_dummies / c_dummies:
    categorical shifters (indicators, first level the reference)."""
    df = df.with_columns((pl.col("kind") == "oob").cast(pl.Float64).alias("oob"), (pl.col("period") >= 5).cast(pl.Float64).alias("ot"))
    xs, cn = dummies(df, "season")
    cn = [f"c:{n}" for n in cn]
    xd_parts, dn = [df.select("oob").to_numpy()], ["oob"]
    xc_parts, cn2 = [xs, df.select("oob", "ot").to_numpy()], [n.removeprefix("c:") for n in cn] + ["oob", "ot"]
    for c in d_cols or []:
        xd_parts.append(df.select(pl.col(c).cast(pl.Float64)).to_numpy())
        dn.append(c)
    for c in c_cols or []:
        xc_parts.append(df.select(pl.col(c).cast(pl.Float64)).to_numpy())
        cn2.append(c)
    for c in d_dummies or []:
        x, n = dummies(df, c)
        xd_parts.append(x)
        dn += n
    for c in c_dummies or []:
        x, n = dummies(df, c)
        xc_parts.append(x)
        cn2 += n
    codes = df["coach_id"].cast(pl.String).to_numpy()
    _, g = np.unique(codes, return_inverse=True)
    return Model(df["challenged"].to_numpy().astype(bool), np.where(df["signal"].to_numpy(), 1.0, -1.0), g,
                 np.column_stack(xd_parts), np.column_stack(xc_parts), dn, cn2, ratio, threshold, nq)


def coach_ids(df: pl.DataFrame) -> np.ndarray:
    """Coach ids in the model's coach order."""
    return np.unique(df["coach_id"].cast(pl.String).to_numpy())


# inference

def restricted_nll(m: Model, th: np.ndarray, fixed: dict[int, float]) -> float:
    """Negative log-likelihood with the parameters in fixed held, the best of two starts: the full estimates and the
    default start. One start can stop at a worse point."""
    return min(m.fit(th, fixed=fixed)[1], m.fit(m.start(), fixed=fixed)[1])


CRIT_HALF = float(chi2.isf(0.10, 1))  # 2.706: 5% for half the chi-square(1) tail
CRIT_MIX = float(brentq(lambda x: 0.5 * chi2.sf(x, 1) + 0.5 * chi2.sf(x, 2) - 0.05, 1.0, 10.0))  # 5.138: 5% for the 50:50 mixture


def shift_cov(m: Model, th: np.ndarray, eps: float = 1e-4) -> tuple[list[int], np.ndarray]:
    """Positions of mu_d, mu_c and the shifters, and their covariance from the observed information: a central-difference
    Hessian of the gradient over those parameters, the two log SDs and rho held at their estimates (the SD of d' can sit
    on the boundary, where the information is singular). A shifter whose column carries no information gets NaN."""
    free = [0, 1] + list(range(5, len(th)))
    h = np.empty((len(free), len(free)))
    for a, i in enumerate(free):
        e = np.zeros_like(th)
        e[i] = eps
        gp, gm = m.nll_grad(th + e)[1], m.nll_grad(th - e)[1]
        h[a] = (gp[free] - gm[free]) / (2 * eps)
    h = 0.5 * (h + h.T)
    ok = np.abs(np.diag(h)) > 1e-8  # a shifter whose column is all zero in this sample carries no information
    cov = np.full((len(free), len(free)), np.nan)
    cov[np.ix_(ok, ok)] = np.linalg.inv(h[np.ix_(ok, ok)])
    return free, cov


def shift_se(m: Model, th: np.ndarray, eps: float = 1e-4) -> dict[str, float]:
    """Standard errors of the shifters (names from position 5 on) and of mu_d and mu_c (shift_cov)."""
    free, cov = shift_cov(m, th, eps)
    se = np.sqrt(np.diag(cov))
    return {m.names[i]: float(se[a]) for a, i in enumerate(free) if i >= 5} | {"mu_d": float(se[0]), "mu_c": float(se[1])}


def boundary_p(lr: float) -> tuple[float, float]:
    """p-values of a likelihood-ratio test of an SD against zero: (mixture, half chi-square(1)). Dropping the SD also
    drops the correlation rho, so the null is the 50:50 mixture of chi-square(1) and chi-square(2) (Self and Liang
    1987; Stram and Lee 1994); half the chi-square(1) tail is the version that ignores rho."""
    if lr <= 0:
        return 1.0, 0.5
    return 0.5 * float(chi2.sf(lr, 1)) + 0.5 * float(chi2.sf(lr, 2)), 0.5 * float(chi2.sf(lr, 1))


def lr_sd(m: Model, th: np.ndarray, nll0: float, k: int) -> tuple[float, float]:
    """Likelihood-ratio test of the standard deviation at position k (2: d', 3: c) against zero: LR and the mixture p
    (boundary_p gives both versions)."""
    nllr = restricted_nll(m, th, {k: LOG_TINY})
    lr = max(2 * (nllr - nll0), 0.0)
    return lr, boundary_p(lr)[0]


def profile(m: Model, th: np.ndarray, nll0: float, k: int, grid: list[float]) -> list[tuple[float, float]]:
    """(value, twice the log-likelihood drop) of the standard deviation at k over the grid."""
    return [(v, 2 * (restricted_nll(m, th, {k: float(np.log(v))}) - nll0)) for v in grid]


def region(prof: list[tuple[float, float]], crit: float = 3.84) -> tuple[float | None, float | None]:
    inside = [v for v, lr in prof if lr <= crit]
    return (inside[0], inside[-1]) if inside else (None, None)


def power_theta(th: np.ndarray, sd_d: float, rho: float) -> np.ndarray:
    t = th.copy()
    t[2], t[4] = np.log(sd_d), np.arctanh(rho)
    return t


def power(m: Model, th: np.ndarray, sd_d: float, reps: int, rng: np.random.Generator, rho: float = 0.0) -> dict:
    """Share of datasets simulated with sd of d' = sd_d and correlation rho between coach d' and c (the other
    parameters at th, the actual trials and coaches) in which the likelihood-ratio test rejects sd of d' = 0 at 5%:
    `power` at the mixture critical value CRIT_MIX, `power_half_chi2` at 2.706. Each simulated fit starts from the
    default start, as the real fit does, and every statistic is saved in `lrs`."""
    t = power_theta(th, sd_d, rho)
    lrs = []
    for _ in range(reps):
        sim = m.simulate(t, rng)
        thf, nf = sim.fit()
        lr, _ = lr_sd(sim, thf, nf, 2)
        lrs.append(float(lr))
    a = np.array(lrs)
    return {"sd_d": sd_d, "rho": rho, "reps": reps, "power": float((a > CRIT_MIX).mean()), "power_half_chi2": float((a > CRIT_HALF).mean()),
            "lr_median": float(np.median(a)), "lrs": lrs}


def split_half(tr: pl.DataFrame, splits: int, rng: np.random.Generator) -> dict[str, float]:
    """Covariances across coaches of hit rates (and of false-alarm rates) between random halves of each coach's
    trials, net of the season x kind cell means: a model-free estimate of the true variance of coach hit and
    false-alarm rates, and of their covariance across halves (hit in one half, false alarm in the other)."""
    x = tr.with_columns(pl.col("challenged").cast(pl.Float64).alias("y"))
    x = x.with_columns((pl.col("y") - pl.col("y").mean().over("season", "kind", "signal")).alias("r"))
    ids = x["coach_id"].to_numpy()
    sig = x["signal"].to_numpy()
    r = x["r"].to_numpy()
    coaches = np.unique(ids)
    out = {"cov_hit": [], "cov_fa": [], "cov_hit_fa": []}
    for _ in range(splits):
        half = rng.random(len(r)) < 0.5
        m = {}
        for name, mask in (("h", sig), ("f", ~sig)):
            for hh in (0, 1):
                sel = mask & (half == bool(hh))
                s = np.bincount(np.searchsorted(coaches, ids[sel]), weights=r[sel], minlength=len(coaches))
                n = np.bincount(np.searchsorted(coaches, ids[sel]), minlength=len(coaches))
                m[(name, hh)] = np.where(n > 0, s / np.maximum(n, 1), np.nan), n
        ok_h = (m[("h", 0)][1] > 0) & (m[("h", 1)][1] > 0)
        ok_f = (m[("f", 0)][1] > 0) & (m[("f", 1)][1] > 0)
        out["cov_hit"].append(np.cov(m[("h", 0)][0][ok_h], m[("h", 1)][0][ok_h])[0, 1])
        out["cov_fa"].append(np.cov(m[("f", 0)][0][ok_f], m[("f", 1)][0][ok_f])[0, 1])
        ok = ok_h & ok_f
        out["cov_hit_fa"].append(0.5 * (np.cov(m[("h", 0)][0][ok], m[("f", 1)][0][ok])[0, 1] + np.cov(m[("h", 1)][0][ok], m[("f", 0)][0][ok])[0, 1]))
    return {k: float(np.mean(v)) for k, v in out.items()}


def split_half_null(tr: pl.DataFrame, draws: int, splits: int, rng: np.random.Generator) -> dict[str, list[float]]:
    """split_half with coach labels permuted within season (no coach structure), per draw."""
    out: dict[str, list[float]] = {"cov_hit": [], "cov_fa": [], "cov_hit_fa": []}
    for _ in range(draws):
        perm = tr.with_columns(pl.Series("_u", rng.random(tr.height))).with_columns(pl.col("coach_id").sort_by("_u").over("season")).drop("_u")
        r = split_half(perm, splits, rng)
        for k in out:
            out[k].append(r[k])
    return out
