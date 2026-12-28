"""Tests for nbachallenge.stats: least squares with fixed effects and the full cluster-robust covariance, linear
combinations, and the logit, against statsmodels."""

import numpy as np
import pandas as pd
import polars as pl
import pytest
import statsmodels.formula.api as smf

from nbachallenge import stats


def frame(n: int = 800, seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 25, n)
    x1, x2 = rng.standard_normal(n), (rng.random(n) < 0.3).astype(float)
    s = rng.integers(0, 4, n)
    y = 0.5 * x1 - 0.2 * x2 + 0.1 * s + rng.standard_normal(25)[g] + rng.standard_normal(n)
    return pl.DataFrame({"y": y, "x1": x1, "x2": x2, "s": s.astype(str), "g": g, "w": x1 * x2})


def test_ols_matches_statsmodels_cluster_covariance() -> None:
    df = frame()
    r = stats.ols(df, "y", ["x1", "x2", "w"], ["s", "g"], "g")
    pdf = pd.DataFrame(df.to_dict(as_series=False))
    sm = smf.ols("y ~ x1 + x2 + w + C(s) + C(g)", pdf).fit(cov_type="cluster", cov_kwds={"groups": pdf["g"]})
    for t in ("x1", "x2", "w"):
        assert r.b(t) == pytest.approx(sm.params[t]) and r.se(t) == pytest.approx(sm.bse[t])
    est, se, p = r.lincom({"x2": 1.0, "w": 1.0})
    tt = sm.t_test("x2 + w = 0")
    assert est == pytest.approx(float(np.squeeze(tt.effect))) and se == pytest.approx(float(np.squeeze(tt.sd)))
    assert p == pytest.approx(float(np.squeeze(tt.pvalue)))
    assert r.n == 800 and r.clusters == 25


def test_ols_drops_rows_with_nulls_in_any_used_column() -> None:
    df = frame().with_columns(pl.when(pl.int_range(pl.len()) < 10).then(None).otherwise(pl.col("x1")).alias("x1"))
    assert stats.ols(df, "y", ["x1"], ["s"], "g").n == 790


def test_logit_matches_statsmodels() -> None:
    rng = np.random.default_rng(2)
    x = rng.standard_normal(500)
    y = (rng.random(500) < 1 / (1 + np.exp(-(0.3 + 1.2 * x)))).astype(float)
    b, cov = stats.logit(np.column_stack([np.ones(500), x]), y)
    sm = smf.logit("y ~ x", pd.DataFrame({"y": y, "x": x})).fit(disp=0)
    assert b == pytest.approx(sm.params.to_numpy(), rel=1e-6) and np.sqrt(np.diag(cov)) == pytest.approx(sm.bse.to_numpy(), rel=1e-5)
