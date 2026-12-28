"""Tests for nbachallenge.sdt: rates, the quadrature likelihood against direct integration, the analytic gradient,
limits of the model, the choice parameterization, fitting and split halves."""

import numpy as np
import polars as pl
import pytest
from scipy import integrate
from scipy.stats import norm

from nbachallenge import sdt


def test_rates_with_the_log_linear_correction() -> None:
    r = sdt.rates(10, 10, 5, 95)
    assert r["H"] == 0.5 and r["F"] == 0.05
    hc, fc = 10.5 / 21, 5.5 / 101
    assert r["d"] == pytest.approx(norm.ppf(hc) - norm.ppf(fc)) and r["c"] == pytest.approx(-(norm.ppf(hc) + norm.ppf(fc)) / 2)


def trials(n_coach: int, n: int, rng: np.random.Generator, sd_c: float = 0.0, mu_d: float = 1.6, mu_c: float = 0.9) -> pl.DataFrame:
    coach = np.repeat(np.arange(n_coach), n)
    signal = rng.random(len(coach)) < 0.1
    uc = sd_c * rng.standard_normal(n_coach)
    p = norm.cdf(np.where(signal, mu_d / 2, -mu_d / 2) - (mu_c + uc[coach]))
    return pl.DataFrame({"coach_id": coach, "signal": signal, "challenged": rng.random(len(p)) < p, "season": "2021-22", "kind": "foul", "period": 4})


def test_rate_table_and_bootstrap_of_a_null_difference() -> None:
    tr = trials(6, 200, np.random.default_rng(1))
    tr = pl.concat([tr.with_columns(pl.lit("fail").alias("prev")), tr.with_columns(pl.lit("success").alias("prev"))])
    t = sdt.rate_table(tr, "prev")
    assert t["hit"].to_list()[0] == t["hit"].to_list()[1] and t["coaches"].to_list() == [6, 6]
    b = sdt.boot_diff(tr, "fail", "success", 20, np.random.default_rng(2))
    assert all(v == (0.0, 0.0, 0.0) for v in b.values())


def small_model(ratio: float = 1.0, threshold: str = "criterion") -> sdt.Model:
    rng = np.random.default_rng(3)
    t = 14
    g = np.array([0] * 7 + [1] * 7)
    xd = rng.standard_normal((t, 1))
    xc = rng.standard_normal((t, 2))
    return sdt.Model(rng.random(t) < 0.4, np.where(rng.random(t) < 0.4, 1.0, -1.0), g, xd, xc, ["a"], ["b", "c"], ratio, threshold)


TH = np.array([1.4, 0.8, np.log(0.3), np.log(0.5), np.arctanh(0.4), 0.2, -0.3, 0.1])


def brute_nll(m: sdt.Model, th: np.ndarray) -> float:
    mu_d, mu_c, sd, sc, rho, delta, beta = m.unpack(th)
    cov = np.array([[sd ** 2, rho * sd * sc], [rho * sd * sc, sc ** 2]])
    inv, det = np.linalg.inv(cov), np.linalg.det(cov)
    total = 0.0
    for gg in range(m.G):
        sel = m.g == gg

        def f(uc: float, ud: float) -> float:
            dd = mu_d + m.xd[sel] @ delta + ud
            cc = mu_c + m.xc[sel] @ beta + uc
            if m.threshold == "choice":
                cc = cc / dd
            p = norm.cdf((m.s[sel] * dd / 2 - cc) / m.sig[sel])
            u = np.array([ud, uc])
            dens = np.exp(-u @ inv @ u / 2) / (2 * np.pi * np.sqrt(det))
            return float(np.prod(np.where(m.y[sel], p, 1 - p)) * dens)
        val, _ = integrate.dblquad(f, -8 * sd, 8 * sd, -8 * sc, 8 * sc, epsabs=1e-13, epsrel=1e-10)
        total += np.log(val)
    return -total


@pytest.mark.parametrize(("ratio", "threshold"), [(1.0, "criterion"), (1.25, "criterion"), (1.0, "choice")])
def test_quadrature_likelihood_equals_direct_integration(ratio: float, threshold: str) -> None:
    m = small_model(ratio, threshold)
    th = TH.copy()
    if threshold == "choice":  # C = log threshold / D needs D > 0 over the coach distribution
        th[2] = np.log(0.1)
    assert m.nll(th) == pytest.approx(brute_nll(m, th), abs=1e-6)


@pytest.mark.parametrize("ratio", [1.0, 0.8])
def test_analytic_gradient_matches_finite_differences(ratio: float) -> None:
    m = small_model(ratio)
    v, g = m.nll_grad(TH)
    assert v == pytest.approx(m.nll(TH))
    assert g == pytest.approx(sdt._numgrad(m.nll, TH), rel=1e-5, abs=1e-7)


def test_vanishing_coach_effects_give_the_pooled_probit() -> None:
    m = small_model()
    th = TH.copy()
    th[2] = th[3] = np.log(1e-9)
    dd = th[0] + m.xd @ th[5:6]
    cc = th[1] + m.xc @ th[6:]
    p = norm.cdf(m.s * dd / 2 - cc)
    assert m.nll(th) == pytest.approx(-np.sum(np.log(np.where(m.y, p, 1 - p))), abs=1e-9)


def test_unequal_variance_scales_the_signal_trials_only() -> None:
    m = small_model(1.25)
    th = TH.copy()
    th[2] = th[3] = np.log(1e-9)
    dd, cc = th[0] + m.xd @ th[5:6], th[1] + m.xc @ th[6:]
    p = norm.cdf(np.where(m.s > 0, (dd / 2 - cc) / 1.25, -dd / 2 - cc))
    assert m.nll(th) == pytest.approx(-np.sum(np.log(np.where(m.y, p, 1 - p))), abs=1e-9)


def test_fit_recovers_parameters_on_a_large_synthetic_sample() -> None:
    df = trials(40, 400, np.random.default_rng(4), sd_c=0.3)
    m = sdt.model(df, nq=9)
    th, _ = m.fit()
    mu_d, mu_c, sd, sc, *_ = m.unpack(th)
    assert mu_d == pytest.approx(1.6, abs=0.15) and mu_c == pytest.approx(0.9, abs=0.1) and sc == pytest.approx(0.3, abs=0.1) and sd < 0.3
    lr, p = sdt.lr_sd(m, th, m.nll(th), 3)
    assert lr > 20 and p < 1e-4
    ud, uc = m.posterior(th)
    assert ud.shape == (40,) and np.std(uc) > 0.1


def test_model_design_follows_pre_run_10() -> None:
    df = pl.DataFrame({"coach_id": [5, 5, 7], "signal": [True, False, False], "challenged": [True, False, True],
                       "season": ["2019-20", "2020-21", "2021-22"], "kind": ["foul", "oob", "foul"], "period": [4, 5, 4]})
    m = sdt.model(df)
    assert m.names == ["mu_d", "mu_c", "log_sd_d", "log_sd_c", "atanh_rho", "d:oob", "c:season=2020-21", "c:season=2021-22", "c:oob", "c:ot"]
    assert m.g.tolist() == [0, 0, 1] and m.xc[1].tolist() == [1.0, 0.0, 1.0, 1.0]


def test_simulation_keeps_the_trials_and_is_reproducible() -> None:
    m = small_model()
    a, b = m.simulate(TH, np.random.default_rng(9)), m.simulate(TH, np.random.default_rng(9))
    assert (a.y == b.y).all() and (a.s == m.s).all() and (a.g == m.g).all()


def test_split_half_covariance_finds_coach_variance_only_when_present() -> None:
    rng = np.random.default_rng(5)
    flat = trials(40, 300, rng).with_columns(pl.lit("2021-22").alias("season"))
    spread = trials(40, 300, rng, sd_c=0.6)
    a, b = sdt.split_half(flat, 20, rng), sdt.split_half(spread, 20, rng)
    assert abs(a["cov_fa"]) < 2e-4 and b["cov_fa"] > 5 * abs(a["cov_fa"]) and b["cov_fa"] > 1e-3


def test_power_parameters_set_the_skill_sd_and_its_correlation() -> None:
    t = sdt.power_theta(TH, 0.3, 0.0)
    assert np.exp(t[2]) == pytest.approx(0.3) and np.tanh(t[4]) == 0.0 and (t[[0, 1, 3, 5, 6, 7]] == TH[[0, 1, 3, 5, 6, 7]]).all()


def test_split_half_null_breaks_coach_structure() -> None:
    rng = np.random.default_rng(7)
    spread = trials(40, 300, rng, sd_c=0.6)
    obs = sdt.split_half(spread, 10, rng)
    null = sdt.split_half_null(spread, 20, 5, rng)
    assert obs["cov_fa"] > max(null["cov_fa"]) and len(null["cov_fa"]) == 20


class _StuckModel:
    """A fit that stops at a worse point when started from the full estimates."""

    def start(self) -> np.ndarray:
        return np.zeros(5)

    def fit(self, th0: np.ndarray, fixed: dict[int, float]) -> tuple[np.ndarray, float]:
        return th0, (110.0 if th0[0] == 1.0 else 107.0)


def test_restricted_fits_take_the_best_of_several_starts() -> None:
    m, th = _StuckModel(), np.ones(5)
    lr, _ = sdt.lr_sd(m, th, 100.0, 3)  # type: ignore[arg-type]
    assert lr == pytest.approx(14.0)
    assert sdt.profile(m, th, 100.0, 3, [0.1]) == [(0.1, pytest.approx(14.0))]  # type: ignore[arg-type]


def test_boundary_p_values_mixture_and_half_chi_square() -> None:
    """Dropping one SD also drops the correlation rho, so the null of an SD on the boundary is the 50:50 mixture of
    chi-square(1) and chi-square(2) (Self and Liang 1987; Stram and Lee 1994); half chi-square(1) is the other
    version."""
    p_mix, p_half = sdt.boundary_p(10.57)
    assert p_half == pytest.approx(0.5 * 0.0011486, rel=1e-3)
    assert p_mix == pytest.approx(0.5 * 0.0011486 + 0.5 * 0.0050679, rel=1e-3)
    assert sdt.boundary_p(0.0) == (1.0, 0.5)
    assert sdt.CRIT_MIX == pytest.approx(5.138, abs=1e-3)
    assert 0.5 * sdt.chi2.sf(sdt.CRIT_MIX, 1) + 0.5 * sdt.chi2.sf(sdt.CRIT_MIX, 2) == pytest.approx(0.05, abs=1e-6)


class _PowerModel:
    """Simulations whose fits record where they start and return preset likelihood ratios."""

    def __init__(self, lrs: list[float]) -> None:
        self.lrs, self.starts = list(lrs), []

    def simulate(self, th: np.ndarray, rng: np.random.Generator) -> "_PowerModel":
        return self

    def start(self) -> np.ndarray:
        return np.zeros(5)

    def fit(self, th0: np.ndarray | None = None, fixed: dict[int, float] | None = None) -> tuple[np.ndarray, float]:
        if not fixed:
            self.starts.append(None if th0 is None else th0.copy())
            return np.zeros(5), 100.0
        return np.zeros(5), 100.0 + self.lrs[(len(self.starts) - 1)] / 2


def test_power_saves_every_statistic_uses_the_mixture_and_starts_like_the_real_fit() -> None:
    m = _PowerModel([1.0, 3.0, 6.0, 9.0])
    r = sdt.power(m, np.zeros(5), 0.3, 4, np.random.default_rng(0))  # type: ignore[arg-type]
    assert r["lrs"] == pytest.approx([1.0, 3.0, 6.0, 9.0])
    assert r["power"] == 0.5 and r["power_half_chi2"] == 0.75
    assert m.starts == [None] * 4  # every simulated fit starts from the default start, as the real fit does


def test_shift_standard_errors_recover_a_known_threshold_shift() -> None:
    """Standard errors of the shifters from the observed information, with the SDs and rho held at their estimates
    (the SD of d' sits on the boundary); a threshold shift of +0.3 on half the trials is recovered within its interval."""
    rng = np.random.default_rng(11)
    df = trials(30, 300, rng, sd_c=0.2)
    shift = rng.random(df.height) < 0.5
    mu_d, mu_c = 1.6, 0.9
    p = norm.cdf(np.where(df["signal"].to_numpy(), mu_d / 2, -mu_d / 2) - (mu_c + 0.3 * shift))
    df = df.with_columns(pl.Series("challenged", rng.random(df.height) < p), pl.Series("x", shift.astype(float)))
    m = sdt.model(df, d_cols=["x"], c_cols=["x"])
    th, _ = m.fit()
    se = sdt.shift_se(m, th)
    est = dict(zip(m.names, th))
    assert set(se) == set(m.names[5:]) | {"mu_d", "mu_c"} and np.isnan(se["c:ot"])
    assert abs(est["c:x"] - 0.3) < 2.5 * se["c:x"] and 0.01 < se["c:x"] < 0.2
    assert abs(est["d:x"]) < 2.5 * se["d:x"]


def test_shift_cov_matches_shift_se_and_is_symmetric() -> None:
    rng = np.random.default_rng(5)
    df = trials(12, 150, rng, sd_c=0.2).with_columns(pl.Series("x", (rng.random(1800) < 0.5).astype(float)))
    m = sdt.model(df, c_cols=["x"])
    th, _ = m.fit()
    free, cov = sdt.shift_cov(m, th)
    se = sdt.shift_se(m, th)
    assert free[:2] == [0, 1] and np.allclose(cov, cov.T, equal_nan=True)
    k = free.index(m.names.index("c:x"))
    assert np.isclose(np.sqrt(cov[k, k]), se["c:x"])
