"""Tests for nbachallenge.appendix: the play-by-play context of a review (margin, timeouts used, review label), the
ex-ante success probability (features, cross-fitted logit, AUC), the previous challenge's attributes on the coach-game
panel, the outcome-bias and review-label models, the instruments tried (check 15) and crew-chief leniency."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import polars as pl
import pytest
import statsmodels.formula.api as smf

from nbachallenge import appendix as ap


def sm_fit(df: pl.DataFrame, formula: str, cluster: str = "coach_id"):  # noqa: ANN201 - statsmodels oracle
    pdf = pd.DataFrame(df.to_dict(as_series=False))
    return smf.ols(formula, pdf).fit(cov_type="cluster", cov_kwds={"groups": pdf[cluster].astype("category").cat.codes})


# the play-by-play context

def pbp_rows() -> pl.DataFrame:
    rows = [  # game_id, order_index, period, sec, location, action_type, sub_type, score_home, score_away
        ("g1", 1, 1, 700.0, "h", "2pt", "Jump Shot", "2", "0"),
        ("g1", 2, 1, 650.0, "v", "Timeout", "Full", None, None),
        ("g1", 3, 2, 500.0, "h", "Timeout", "Full", None, None),
        ("g1", 4, 2, 400.0, "v", "3pt", "Jump Shot", "2", "3"),
        ("g1", 5, 2, 300.0, "h", "Timeout", "Full", None, None),  # at the review's clock: the challenge's own timeout
        ("g1", 6, 2, 300.0, "", "Instant Replay", "Coach Challenge Ruling Stands", None, None),
        ("g1", 7, 2, 200.0, "h", "Timeout", "Full", None, None),  # after the review
        ("g2", 1, 1, 600.0, "v", "Timeout", "Full", None, None),
        ("g2", 2, 1, 500.0, "", "Instant Replay", "Coach Challenge Support Ruling", None, None),
        ("g2", 3, 1, 400.0, "", "Foul", "Personal", None, None),
    ]
    cols = ["game_id", "order_index", "period", "sec", "location", "action_type", "sub_type", "score_home", "score_away"]
    return pl.DataFrame(rows, schema=cols, orient="row")


def test_review_context_margin_timeouts_and_label() -> None:
    ch = pl.DataFrame({"game_id": ["g1", "g2", "g2"], "oi": [6, 2, 3], "challenger": ["HOM", "AWY", "AWY"], "home": ["HOM", "HOM", "HOM"]})
    ctx = ap.review_context(pbp_rows(), ch).sort("game_id", "oi")
    g1 = ctx.filter(pl.col("game_id") == "g1")
    assert g1["margin"].item() == -1 and g1["to_used"].item() == 1 and g1["label"].item() == "Coach Challenge Ruling Stands"
    g2 = ctx.filter(pl.col("game_id") == "g2").sort("oi")
    # scores before any scoring row are 0; the away team's timeout counts; a row that is not a review has no label
    assert g2["margin"].to_list() == [0, 0] and g2["to_used"].to_list() == [1, 1]
    assert g2["label"].to_list() == ["Coach Challenge Support Ruling", None]


def test_review_context_away_side_and_unknown_challenger() -> None:
    p = pbp_rows()
    away = ap.review_context(p, pl.DataFrame({"game_id": ["g1"], "oi": [6], "challenger": ["AWY"], "home": ["HOM"]}))
    assert away["margin"].item() == 1 and away["to_used"].item() == 1  # the visitors' timeout at 650
    none = ap.review_context(p, pl.DataFrame({"game_id": ["g1"], "oi": [6], "challenger": [None], "home": ["HOM"]},
                                             schema={"game_id": pl.String, "oi": pl.Int64, "challenger": pl.String, "home": pl.String}))
    assert none["margin"].item() == 1 and none["to_used"].item() == 1  # no challenger reads as the visitors


# features of the ex-ante model

def challenge_table() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    d0 = date(2021, 11, 1)
    ch = pl.DataFrame({
        "season": ["2021-22"] * 6,
        "game_id": ["a", "a", "b", "c", "d", "e"],
        "date": [d0, d0, d0 + timedelta(days=2), d0 + timedelta(days=20), d0 + timedelta(days=20), d0 + timedelta(days=2)],
        "period": [1, 4, 2, 5, 3, 1], "sec": [300.0, 60.0, 100.0, 10.0, 50.0, 30.0],
        "home": ["X", "X", "Z", "X", "X", "X"], "challenger": ["X", "X", "Y", "X", "X", "X"],
        "ctype": ["foul", "foul", "oob", "unknown", "foul", "foul"], "ctype_pbp": [None, None, None, "oob", None, None],
        "type_from_log": [True, True, True, False, True, True],
        "initial_call": ["Shooting Foul", "Offensive Charge", "Out of Bounds", None, "Loose Ball Foul", "Personal Foul"],
        "won": [True, False, True, True, False, True], "oi": [10, 20, 5, 7, None, 9],
    })
    tg = pl.DataFrame({"game_id": ["a", "b", "c", "d", "e"], "team": ["X", "Y", "X", "X", "X"], "coach_id": [1, 2, 1, 1, 1]})
    ctx = pl.DataFrame({"game_id": ["a", "a", "b", "c", "e"], "oi": [10, 20, 5, 7, 9], "margin": [30, -3, 2, None, 1],
                        "to_used": [2, 9, 1, None, 0], "label": [None, "Coach Challenge Ruling Stands", None, None, None]})
    return ch, tg, ctx


def test_features_codes_the_covariates() -> None:
    ch, tg, ctx = challenge_table()
    f = ap.features(ch, tg, ctx).sort("cid")
    a1, a2 = f.filter(pl.col("game_id") == "a").sort("period").iter_rows(named=True)
    assert (a1["call"], a2["call"]) == ("shooting", "offensive") and a1["ct"] == "foul"
    assert a1["second"] == 0 and a2["second"] == 1 and a1["late"] == 0 and a2["late"] == 1
    assert a1["mg"] == 25 and a2["tou"] == 7 and a1["home_ch"] == 1 and a1["per"] == "1"
    c = f.filter(pl.col("game_id") == "c").row(0, named=True)
    assert c["ct"] == "oob" and c["per"] == "ot" and c["late"] == 1 and c["modelled"] is False
    assert f.filter(pl.col("game_id") == "b")["call"].item() == "possession"
    assert f.filter(pl.col("game_id") == "d")["mg_na"].item() == 1 and f.filter(pl.col("game_id") == "d")["mg"].item() == 0


def test_features_shrunk_own_and_league_rates() -> None:
    """Both rates shrink toward the league's success rate over the season's challenges on earlier dates, seeded with
    50 challenges at the previous season's rate (0.5 in the first season)."""
    ch, tg, ctx = challenge_table()
    f = ap.features(ch, tg, ctx)
    lr0, lr2, lr20 = 0.5, (25 + 1) / 52, (25 + 3) / 54  # days 0, 2 and 20: game a (1 of 2) before day 2; a, b, e (3 of 4) before day 20
    a = f.filter(pl.col("game_id") == "a")
    assert a["own_rate"].to_list() == pytest.approx([lr0, lr0])  # nothing before the first game
    # game d (day 20): coach 1 had a (1 of 2) and e (1 of 1) on earlier dates; c is on the same date (not counted)
    d = f.filter(pl.col("game_id") == "d").row(0, named=True)
    assert d["own_rate"] == pytest.approx((2 + 5 * lr20) / (3 + 5))
    # league foul rate in the 14 days before day 20 (days 6..19): none; before day 2 (days -12..1): game a's two foul challenges
    assert d["v_rate"] == pytest.approx(lr20)
    e = f.filter(pl.col("game_id") == "e").row(0, named=True)
    assert e["v_rate"] == pytest.approx((1 + 10 * lr2) / (2 + 10))


def test_league_rate_is_seeded_by_the_previous_season() -> None:
    x = pl.DataFrame({"season": ["2021-22"] * 3 + ["2022-23"] * 2, "date": [date(2022, 1, 1)] * 3 + [date(2022, 10, 20), date(2022, 10, 22)],
                      "won": [True, False, False, True, True]})
    out = ap.league_rate_before(x)
    assert out.filter(pl.col("season") == "2022-23")["lr"].to_list() == pytest.approx([1 / 3, (50 / 3 + 1) / 51])


def test_features_use_nothing_from_the_review_s_date_or_later() -> None:
    ch, tg, ctx = challenge_table()
    f0 = ap.features(ch, tg, ctx)
    late = ch.with_columns(pl.when(pl.col("date") >= date(2021, 11, 3)).then(~pl.col("won")).otherwise(pl.col("won")).alias("won"))
    f1 = ap.features(late, tg, ctx)
    early = (pl.col("date") <= date(2021, 11, 3))  # the rows of day 2 and before: their own outcomes on day 2 changed, not their features
    cols = ["cid", "own_rate", "v_rate"]
    assert f0.filter(early).select(cols).sort("cid").equals(f1.filter(early).select(cols).sort("cid"))


def test_the_model_fits_the_main_seasons_only() -> None:
    ch, tg, ctx = challenge_table()
    ch = ch.with_columns(pl.when(pl.col("game_id") == "e").then(pl.lit("2026-27")).otherwise(pl.col("season")).alias("season"))
    f = ap.features(ch, tg, ctx)
    assert f.filter(pl.col("game_id") == "e")["modelled"].item() is False
    assert f.filter(pl.col("game_id") == "a")["modelled"].to_list() == [True, True]


# cross-fitting and the AUC

def model_frame(n: int = 1500, seed: int = 2) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    ct = rng.choice(["foul", "oob", "gt_bi"], n, p=[0.7, 0.25, 0.05])
    call = np.where(ct == "oob", "possession", np.where(ct == "gt_bi", rng.choice(["gt_bi", "none"], n), rng.choice(["foul_other", "offensive"], n)))
    x = {"ct": ct, "call": call, "late": rng.integers(0, 2, n), "per": rng.choice(["1", "2", "3", "4", "ot"], n, p=[0.2, 0.2, 0.2, 0.35, 0.05]),
         "mg": rng.integers(-25, 26, n).astype(float), "mg_na": (rng.random(n) < 0.02).astype(int), "tou": rng.integers(0, 8, n),
         "home_ch": rng.integers(0, 2, n), "second": rng.integers(0, 2, n), "season": rng.choice(["2021-22", "2022-23"], n),
         "own_rate": rng.uniform(0.3, 0.8, n), "v_rate": rng.uniform(0.3, 0.8, n), "game_id": rng.integers(0, 400, n).astype(str)}
    eta = -0.2 + 0.8 * (ct == "oob") - 0.3 * x["late"] + 0.01 * x["mg"] - 0.08 * x["tou"] + 1.0 * x["v_rate"]
    x["y"] = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    return pl.DataFrame(x).with_row_index("cid")


def test_cross_fit_matches_statsmodels_with_nested_categories() -> None:
    m = model_frame()
    folds = ap.fold_ids(m["game_id"].unique().sort().to_list(), np.random.default_rng(5))
    m = m.with_columns(pl.col("game_id").replace_strict(folds, return_dtype=pl.Int64).alias("fold"))
    p = ap.cross_fit(m)
    pdf = pd.DataFrame(m.to_dict(as_series=False))
    # C(call) spans C(ct) (call types nest in the coarse calls), so this is the same model without the redundant columns
    form = "y ~ C(call) + late + C(per) + mg + I(mg**2) + mg_na + tou + home_ch + second + C(season) + own_rate + v_rate"
    want = np.full(len(pdf), np.nan)
    for k in range(ap.FOLDS):
        tr, te = pdf["fold"] != k, pdf["fold"] == k
        r = smf.logit(form, pdf[tr]).fit(disp=0)
        want[te.to_numpy()] = r.predict(pdf[te]).to_numpy()
    assert p == pytest.approx(want, abs=1e-6)


def test_fold_ids_put_each_game_in_one_fold_reproducibly() -> None:
    games = [f"g{i}" for i in range(50)]
    a, b = ap.fold_ids(games, np.random.default_rng(1)), ap.fold_ids(games, np.random.default_rng(1))
    assert a == b and set(a) == set(games) and set(a.values()) <= set(range(ap.FOLDS))
    assert list(a.values()) == np.random.default_rng(1).integers(0, ap.FOLDS, 50).tolist()


def test_cross_fit_refuses_a_level_missing_from_a_training_fold() -> None:
    m = model_frame(400).with_columns(pl.when(pl.col("cid") < 300).then(1).otherwise(0).alias("fold"))
    m = m.with_columns(pl.when(pl.col("cid") >= 300).then(pl.lit("2030-31")).otherwise(pl.col("season")).alias("season"))
    with pytest.raises(ValueError, match="2030-31"):
        ap.cross_fit(m)


def test_auc_equals_pairwise_count_with_ties_as_half() -> None:
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 300)
    p = np.round(rng.random(300) + 0.3 * y, 1)  # many ties
    pos, neg = p[y == 1], p[y == 0]
    want = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
    assert ap.auc(y, p) == pytest.approx(want)


# the previous challenge on the panel

def test_last_in_game_and_with_previous() -> None:
    ch = pl.DataFrame({"game_id": ["g1", "g1", "g2"], "team": ["X", "X", "X"], "period": [2, 2, 1], "sec": [100.0, 30.0, 50.0],
                       "won": [True, False, True], "p": [0.9, 0.2, 0.6]})
    tg = pl.DataFrame({"game_id": ["g1", "g2"], "team": ["X", "X"], "coach_id": [7, 7]})
    last = ap.last_in_game(ch, tg, ["won", "p"]).rename({"won": "won_check"})
    assert last.sort("game_id")["p"].to_list() == [0.2, 0.6]
    pn = pl.DataFrame({"coach_id": [7, 7, 7], "season": "2021-22", "game_id": ["g1", "g0", "g2"], "n": [2, 0, 1],
                       "prev_won": [None, False, False], "lead_won": [None, True, None], "prev_gid": [None, "g1", "g1"], "week": [0, 0, 1]})
    f = ap.with_previous(pn, last, ["2021-22"])
    assert f["prev_p"].to_list() == [None, 0.2, 0.2] and f["prev_fail"].to_list() == [None, 1, 1]
    assert f.select((pl.col("prev_won") == pl.col("prev_won_check")) | pl.col("prev_won").is_null()).to_series().all()
    with pytest.raises(ValueError, match="prev_won"):
        ap.with_previous(pn, last.rename({"won_check": "won"}), ["2021-22"])


def panel_frame(n: int = 4000, seed: int = 6) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.2, 0.9, n)
    fail = (rng.random(n) > p).astype(int)
    return pl.DataFrame({"coach_id": rng.integers(0, 25, n), "season": rng.choice(["2021-22", "2022-23", "2023-24", "2024-25"], n),
                         "week": rng.integers(0, 10, n), "prev_fail": fail, "prev_p": p, "gap": rng.choice([1, 1, 2, 5], n),
                         "any_ch": (rng.random(n) < 0.45 - 0.05 * fail).astype(int)})


def test_outcome_bias_terciles_and_surprise_against_statsmodels() -> None:
    f = panel_frame().with_columns(pl.when(pl.int_range(pl.len()) < 5).then(None).otherwise(pl.col("prev_p")).alias("prev_p"))
    r = ap.outcome_bias(f)
    g = f.drop_nulls("prev_p").filter(pl.col("gap") == 1)  # the previous challenge in the immediately previous game
    lo, hi = g["prev_p"].quantile(1 / 3), g["prev_p"].quantile(2 / 3)
    assert r["n"] == g.height < 3995 and r["cuts"] == pytest.approx((lo, hi))
    g = g.with_columns(pl.when(pl.col("prev_p") < lo).then(pl.lit("low")).when(pl.col("prev_p") < hi).then(pl.lit("mid")).otherwise(pl.lit("high")).alias("t"))
    g = g.with_columns(*[(pl.col("prev_fail") * (pl.col("t") == t)).alias(f"f_{t}") for t in ("low", "mid", "high")],
                       *[(pl.col("t") == t).cast(pl.Int64).alias(f"t_{t}") for t in ("mid", "high")],
                       (1 - pl.col("prev_p")).alias("e"), (pl.col("prev_fail") - (1 - pl.col("prev_p"))).alias("s"))
    fe = "C(coach_id) + C(season) + C(week)"
    sm = sm_fit(g, f"any_ch ~ f_low + f_mid + f_high + t_mid + t_high + {fe}")
    assert r["tercile"]["high"][0] == pytest.approx(sm.params["f_high"]) and r["tercile"]["low"][1] == pytest.approx(sm.bse["f_low"])
    tt = sm.t_test("f_high - f_low = 0")
    assert r["high_minus_low"][0] == pytest.approx(float(np.squeeze(tt.effect))) and r["high_minus_low"][2] == pytest.approx(float(np.squeeze(tt.pvalue)))
    sm2 = sm_fit(g, f"any_ch ~ e + s + {fe}")
    assert r["expected"][0] == pytest.approx(sm2.params["e"]) and r["surprise"][1] == pytest.approx(sm2.bse["s"])
    assert r["equality"][1] == pytest.approx(float(np.squeeze(sm2.t_test("e - s = 0").sd)))
    sm0 = sm_fit(g, f"any_ch ~ prev_fail + {fe}")
    assert r["baseline"][0] == pytest.approx(sm0.params["prev_fail"])


def test_outcome_type_codes_success_stands_support_other() -> None:
    d = pl.DataFrame({"won": [True, False, False, False, False], "label": ["Coach Challenge Overturn Ruling", "Coach Challenge Ruling Stands",
                                                                            "Coach Challenge Support Ruling", "Coach Challenge Overturn Ruling", None]})
    assert d.select(ap.outcome_type()).to_series().to_list() == ["success", "stands", "support", "other", "other"]


def test_review_labels_against_statsmodels_and_by_era() -> None:
    rng = np.random.default_rng(8)
    f = panel_frame().with_columns(pl.Series("prev_otype", rng.choice(["success", "stands", "support", "other"], 4000, p=[0.5, 0.25, 0.2, 0.05])))
    r = ap.review_labels(f)
    fe = "C(coach_id) + C(season) + C(week)"
    g = f.with_columns(*[(pl.col("prev_otype") == t).cast(pl.Int64).alias(f"prev_{t}") for t in ("stands", "support", "other")])
    sm = sm_fit(g, f"any_ch ~ prev_stands + prev_support + prev_other + {fe}")
    assert r["all"]["stands"][0] == pytest.approx(sm.params["prev_stands"]) and r["all"]["support"][1] == pytest.approx(sm.bse["prev_support"])
    assert r["all"]["test"][2] == pytest.approx(float(np.squeeze(sm.t_test("prev_stands - prev_support = 0").pvalue)))
    sm_b = sm_fit(g.filter(pl.col("season") < "2023-24"), f"any_ch ~ prev_stands + prev_support + prev_other + {fe}")
    assert r["before"]["stands"][0] == pytest.approx(sm_b.params["prev_stands"]) and r["before"]["n"] == int(sm_b.nobs)
    assert r["from"]["n"] + r["before"]["n"] == 4000


# check 15: instruments

def test_leave_game_out_rate_window_and_own_game() -> None:
    d0 = date(2022, 1, 10)
    c = pl.DataFrame({"game_id": ["a", "a", "b", "c", "d", "e"], "ct": ["foul", "foul", "foul", "foul", "foul", "oob"],
                      "date": [d0, d0, d0 + timedelta(days=1), d0 - timedelta(days=1), d0 + timedelta(days=2), d0],
                      "won": [False, True, False, True, False, False]})
    r = ap.leave_game_out(c)
    a = r.filter(pl.col("game_id") == "a").row(0, named=True)
    assert a["lo_n"] == 2 and a["lo_fail"] == pytest.approx(0.5)  # b (+1 day) failed, c (-1 day) won; d (+2) outside
    e = r.filter(pl.col("game_id") == "e").row(0, named=True)
    assert e["lo_n"] == 0 and e["lo_fail"] is None


def test_instruments_first_stage_f_is_squared_t() -> None:
    rng = np.random.default_rng(9)
    n = 3000
    f = pl.DataFrame({"coach_id": rng.integers(0, 20, n), "season": rng.choice(["2023-24", "2024-25", "2025-26"], n), "week": rng.integers(0, 8, n),
                      "prev_ct": rng.choice(["foul", "oob", "gt_bi"], n, p=[0.7, 0.25, 0.05]), "prev_lo_fail": rng.uniform(0.2, 0.8, n),
                      "prev_lo_n": rng.integers(0, 20, n)})
    f = f.with_columns(pl.Series("prev_fail", (rng.random(n) < 0.5 + 0.2 * f["prev_lo_fail"].to_numpy()).astype(int)),
                       pl.Series("any_ch", (rng.random(n) < 0.4).astype(int)))
    r = ap.instruments(f)
    g = f.with_columns(((pl.col("prev_ct") == "oob") & (pl.col("season") >= "2025-26")).cast(pl.Int64).alias("z_rc"))
    fe = "C(coach_id) + C(season) + C(week) + C(prev_ct)"
    sm = sm_fit(g, f"prev_fail ~ z_rc + {fe}")
    assert r["z1_first"][0] == pytest.approx(sm.params["z_rc"]) and r["z1_first"][1] == pytest.approx(sm.bse["z_rc"])
    assert r["z1_F"] == pytest.approx(float(sm.wald_test("z_rc = 0", scalar=True).statistic))
    g2 = g.filter(pl.col("prev_lo_n") >= 5)
    sm2 = sm_fit(g2, f"any_ch ~ prev_lo_fail + prev_fail + {fe}")
    assert r["z2_n"] == g2.height and r["z2_holding_own"][0] == pytest.approx(sm2.params["prev_lo_fail"])
    assert r["z2_F"] == pytest.approx((r["z2_first"][0] / r["z2_first"][1]) ** 2)


# crew-chief leniency


def leniency_challenges(n: int = 3000, seed: int = 10) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    games = [f"00221{i:05d}" for i in range(1200)]
    gid = rng.choice(games, n)
    seasons = np.where(rng.random(n) < 0.5, "2021-22", "2022-23")
    ch = pl.DataFrame({"game_id": gid, "season": seasons, "challenger": rng.choice(["A", "B", "C", "D", "E", "F"], n),
                       "ctype": rng.choice(["foul", "oob"], n, p=[0.8, 0.2]), "won": rng.random(n) < 0.5})
    tg = pl.DataFrame({"game_id": np.repeat(games, 6), "team": np.tile(["A", "B", "C", "D", "E", "F"], 1200)}).with_columns(
        pl.col("team").replace_strict({"A": 1, "B": 2, "C": 3, "D": 4, "E": 5}, default=None, return_dtype=pl.Int64).alias("coach_id"))  # F: no coach
    cc = pl.DataFrame({"game_id": games, "chief": rng.integers(0, 12, 1200)})
    return ch, tg, cc


def test_ex_ante_gives_rows_without_a_game_one_fold() -> None:
    m = model_frame(1500).with_columns(pl.when(pl.col("cid") < 4).then(None).otherwise(pl.col("game_id")).alias("game_id"),
                                       pl.lit(True).alias("modelled"), pl.lit(0).alias("mg_na"), pl.lit("log").alias("source"))
    pred, diag = ap.ex_ante(m, np.random.default_rng(1))
    assert pred.height == 1500 and pred["p"].is_not_null().all() and np.isfinite(diag["brier"])


# the extended predictor: the crew's earlier success rate and foul trouble on the floor

def test_crew_rate_uses_each_official_s_earlier_dates_only_and_shrinks() -> None:
    d0 = date(2021, 11, 1)
    x = pl.DataFrame({"cid": [0, 1, 2, 3], "game_id": ["g1", "g1", "g2", "g3"], "date": [d0, d0, d0 + timedelta(days=1), d0 + timedelta(days=2)],
                      "won": [True, True, False, None], "lr": [0.5, 0.5, 0.5, 0.6]})
    off = pl.DataFrame({"game_id": ["g1"] * 3 + ["g2"] * 3 + ["g3"] * 3, "official_id": [1, 2, 3, 1, 4, 5, 1, 2, 6]})
    out = ap.crew_rate(x, off).sort("cid")
    k = ap.W_CREW
    # g1 (day 0): nothing earlier for anyone, so the league rate; g2 (day 1): official 1 had two successes on day 0
    assert out["crew_rate"].to_list()[:2] == pytest.approx([0.5, 0.5])
    assert out["crew_rate"][2] == pytest.approx(((2 + k * 0.5) / (2 + k) + 0.5 + 0.5) / 3)
    # g3 (day 2): official 1 had 2 of 3, official 2 had 2 of 2, official 6 nothing; the row's own missing outcome is not counted
    assert out["crew_rate"][3] == pytest.approx(((2 + k * 0.6) / (3 + k) + (2 + k * 0.6) / (2 + k) + 0.6) / 3)


def test_crew_rate_falls_back_to_the_league_rate_without_officials() -> None:
    x = pl.DataFrame({"cid": [0], "game_id": ["g9"], "date": [date(2021, 11, 1)], "won": [True], "lr": [0.55]})
    off = pl.DataFrame({"game_id": ["g1"], "official_id": [1]})
    assert ap.crew_rate(x, off)["crew_rate"].to_list() == pytest.approx([0.55])


def foul_rows() -> pl.DataFrame:
    on = {f"off_player_{i}": 10 + i for i in range(1, 6)} | {f"def_player_{i}": 20 + i for i in range(1, 6)}
    rows = [  # order_index, period, sec, action_type, description, person_id, location
        (1, 1, 500.0, "Foul", "A S.FOUL (P1.T1) (X.Ref)", 11, "h"),
        (2, 2, 400.0, "Foul", "A P.FOUL (P2.T1) (X.Ref)", 11, "h"),
        (3, 3, 300.0, "Foul", "B S.FOUL (P3.T1) (X.Ref)", 12, "h"),
        (4, 3, 250.0, "Foul", "B S.FOUL (P4.T2) (X.Ref)", 12, "h"),
        (5, 3, 240.0, "Foul", "C S.FOUL (P5.T3) (X.Ref)", 19, "h"),  # a bench player: not on the floor at the review
        (6, 3, 230.0, "Foul", "D S.FOUL (P5.T1) (X.Ref)", 21, "v"),  # the other team
        (7, 3, 201.0, "Foul", "B S.FOUL (P5.T4) (X.Ref)", 12, "h"),  # within 2 s of the review: the challenged call itself
        (8, 3, 200.0, "Instant Replay", "Coach Challenge", None, ""),
    ]
    p = pl.DataFrame(rows, schema=["order_index", "period", "sec", "action_type", "description", "person_id", "location"], orient="row")
    return p.with_columns(pl.lit("g1").alias("game_id"), *[pl.lit(v).alias(k) for k, v in on.items()])


def test_foul_trouble_counts_the_challenger_s_players_on_the_floor_before_the_call() -> None:
    ch = pl.DataFrame({"game_id": ["g1", "g1"], "oi": [8, 8], "challenger": ["HHH", "VVV"], "home": ["HHH", "HHH"]})
    out = ap.foul_trouble(foul_rows(), ch.head(1))
    r = out.row(0, named=True)
    # home players on the floor: 11 (2 fouls) and 12 (4 fouls before the call; the fifth at the review's clock is left out)
    assert (r["ft"], r["ft_trouble"], r["ft_na"]) == (4, 1, 0)  # four fouls in the 3rd quarter is trouble
    v = ap.foul_trouble(foul_rows(), ch.tail(1)).row(0, named=True)
    assert (v["ft"], v["ft_trouble"], v["ft_na"]) == (5, 1, 0)


def test_foul_trouble_without_a_lineup_is_missing() -> None:
    p = foul_rows().with_columns(*[pl.lit(None, pl.Int64).alias(f"{s}_player_{i}") for s in ("off", "def") for i in range(1, 6)])
    ch = pl.DataFrame({"game_id": ["g1"], "oi": [8], "challenger": ["HHH"], "home": ["HHH"]})
    r = ap.foul_trouble(p, ch).row(0, named=True)
    assert (r["ft"], r["ft_trouble"], r["ft_na"]) == (0, 0, 1)


def test_ex_ante_takes_extra_numeric_features() -> None:
    rng = np.random.default_rng(3)
    m = model_frame(1500).with_columns(pl.lit(True).alias("modelled"), pl.lit("log").alias("source"),
                                       pl.Series("crew_rate", rng.uniform(0.3, 0.7, 1500)), pl.Series("ft", rng.integers(0, 6, 1500)))
    base, _ = ap.ex_ante(m, np.random.default_rng(1))
    ext, diag = ap.ex_ante(m, np.random.default_rng(1), nums=[*ap.NUMS, "crew_rate", "ft"])
    assert ext["p"].is_not_null().all() and not np.allclose(base["p"].to_numpy(), ext["p"].to_numpy())


def test_with_extra_gives_a_missing_lineup_the_period_mean() -> None:
    """Too few challenges lack a lineup (22 of 6,759) for an indicator of their own: in a training fold their outcomes
    can all agree, and the logit then has no maximum."""
    feat = pl.DataFrame({"cid": [0, 1, 2, 3], "game_id": ["g1", "g2", "g3", "g4"], "oi": [1, 2, 3, None], "challenger": "AAA", "per": ["4", "4", "4", "1"],
                         "date": [date(2021, 11, 1)] * 4, "won": [True] * 4, "lr": [0.5] * 4})
    off = pl.DataFrame({"game_id": ["g1"], "official_id": [1]})
    fc = pl.DataFrame({"game_id": ["g1", "g2", "g3"], "oi": [1, 2, 3], "challenger": "AAA", "ft": [2, 5, 0], "ft_trouble": [0, 1, 0], "ft_na": [0, 0, 1]})
    out = ap.with_extra(feat, off, fc).sort("cid")
    assert out["ft"].to_list() == pytest.approx([2, 5, 3.5, 3.5])  # no period-1 lineup at all: the overall mean
    assert out["ft_trouble"].to_list() == pytest.approx([0, 1, 0.5, 0.5])
    assert "ft_na" not in ap.EXTRA_NUMS


# check 41: which failures are followed by fewer challenges

def test_mean_prediction_averages_the_fold_draws_and_is_reproducible() -> None:
    m = model_frame(1500).with_columns(pl.lit(True).alias("modelled"), pl.lit("log").alias("source"))
    a, dg = ap.mean_prediction(m, [1, 2, 3])
    each = [ap.ex_ante(m, np.random.default_rng(s))[0].sort("cid")["p"].to_numpy() for s in (1, 2, 3)]
    assert a.sort("cid")["p"].to_numpy() == pytest.approx(np.mean(each, axis=0))
    assert dg["draws"] == 3 and dg["auc"] == pytest.approx(ap.auc(m["y"].to_numpy(), a.sort("cid")["p"].to_numpy()))


def test_forward_prediction_uses_earlier_seasons_only() -> None:
    m = model_frame(1500).with_columns(pl.lit(True).alias("modelled"))
    out = ap.forward_prediction(m).sort("cid")
    first = m.sort("cid")["season"].to_numpy() == "2021-22"
    p = out["p"].to_numpy()
    assert out["p"].is_null().to_numpy()[first].all() and np.isfinite(p[~first].astype(float)).all()
    flipped = m.with_columns(pl.when(pl.col("season") == "2022-23").then(1 - pl.col("y")).otherwise(pl.col("y")).alias("y"))
    assert ap.forward_prediction(flipped).sort("cid")["p"].to_numpy()[~first].astype(float) == pytest.approx(p[~first].astype(float))


def test_by_tercile_and_by_timing_against_statsmodels() -> None:
    g = panel_frame().filter(pl.col("gap") == 1)
    rng = np.random.default_rng(4)
    g = g.with_columns(pl.Series("prev_late", rng.integers(0, 2, g.height)))
    fe = "C(coach_id) + C(season) + C(week)"
    r = ap.by_tercile(g, "prev_fail", "prev_p")
    ob = ap.outcome_bias(g)
    assert r["high_minus_low"] == pytest.approx(ob["high_minus_low"]) and r["low"] == pytest.approx(ob["tercile"]["low"]) and r["n"] == ob["n"]
    assert sum(r["counts"].values()) == r["n"]
    t = ap.by_timing(g, "prev_fail", "prev_late")
    h = g.with_columns((pl.col("prev_fail") * (1 - pl.col("prev_late"))).alias("fe_"), (pl.col("prev_fail") * pl.col("prev_late")).alias("fl"))
    sm = sm_fit(h, f"any_ch ~ fe_ + fl + prev_late + {fe}")
    assert t["early"][0] == pytest.approx(sm.params["fe_"]) and t["late"][1] == pytest.approx(sm.bse["fl"])
    assert t["late_minus_early"][0] == pytest.approx(sm.params["fl"] - sm.params["fe_"])
    c = ap.by_chance(g, "prev_fail", "prev_p", ["prev_late"])
    z = (h["prev_p"] - h["prev_p"].mean()) / h["prev_p"].std()
    h = h.with_columns(z.alias("z"), (z * h["prev_fail"]).alias("fz"))
    sm2 = sm_fit(h, f"any_ch ~ prev_fail + z + fz + prev_late + fl + {fe}")
    assert c["slope"][0] == pytest.approx(sm2.params["fz"]) and c["slope"][1] == pytest.approx(sm2.bse["fz"])


def test_next_challenge_frame_pairs_a_game_with_the_coach_s_challenge_in_the_next_one() -> None:
    pn = pl.DataFrame({"coach_id": [1, 1, 1, 1], "season": ["2021-22"] * 4, "gi": [0, 1, 2, 3], "game_id": ["a", "b", "c", "d"], "n": [0, 1, 0, 2]})
    last = pl.DataFrame({"coach_id": [1, 1], "game_id": ["b", "d"], "won": [True, False], "p": [0.6, 0.3]})
    f = pn.with_columns((pl.col("n") > 0).cast(pl.Int64).alias("any_ch"))
    out = ap.next_challenge(f, pn, last).sort("gi")
    assert out["game_id"].to_list() == ["a", "c"] and out["next_fail"].to_list() == [0, 1] and out["next_p"].to_list() == [0.6, 0.3]


def test_cross_fit_leaves_out_an_indicator_whose_rows_share_one_outcome() -> None:
    """A rare indicator (no margin: 15 of 6,759) can have one outcome in a training set; its coefficient then has no
    maximum. That fold leaves the indicator out; the other rows' predictions are those of the model without it."""
    m = model_frame(1500).with_columns(pl.when(pl.col("cid") < 3).then(1).otherwise(0).alias("mg_na"), pl.when(pl.col("cid") < 3).then(1).otherwise(pl.col("y")).alias("y"),
                                       (pl.col("cid") % 5).alias("fold"))
    p = ap.cross_fit(m)
    assert np.isfinite(p).all() and p.min() > 0 and p.max() < 1
    assert p == pytest.approx(ap.cross_fit(m, nums=[v for v in ap.NUMS if v != "mg_na"]))


def test_season_rank_orders_challenges_within_season_and_type() -> None:
    x = pl.DataFrame({"season": ["a", "a", "a", "b", "b"], "ct": ["foul", "foul", "oob", "foul", "foul"], "p": [0.2, 0.4, 0.9, 0.7, None]})
    assert x.with_columns(ap.season_rank())["p_rank"].to_list() == [0.5, 1.0, 1.0, 1.0, None]


def test_against_none_compares_each_kind_of_previous_game_with_one_without_a_challenge() -> None:
    f = panel_frame()
    rng = np.random.default_rng(6)
    f = f.with_columns(pl.Series("prev_late", rng.integers(0, 2, f.height)), pl.Series("gi", rng.integers(0, 6, f.height)))
    r = ap.against_none(f)
    h = f.filter(pl.col("gi") > 0).with_columns(
        *[((pl.col("gap") == 1) & (pl.col("prev_fail") == a) & (pl.col("prev_late") == b)).fill_null(False).cast(pl.Int64).alias(n)
          for n, a, b in (("ef", 1, 0), ("es", 0, 0), ("lf", 1, 1), ("ls", 0, 1))])
    sm = sm_fit(h, "any_ch ~ ef + es + lf + ls + C(coach_id) + C(season) + C(week)")
    assert r["n"] == h.height and r["early failure"][0] == pytest.approx(sm.params["ef"]) and r["late success"][1] == pytest.approx(sm.bse["ls"])
    assert r["early minus late failure"][0] == pytest.approx(sm.params["ef"] - sm.params["lf"])
