"""Run the analyses on the built tables: regular season 2019-20 to 2025-26; opportunities with a challenge and a timeout
held (lead) and with a challenge held (beside); 2026-27 in the appendix only. Writes <root>/pipeline/results/
<section>.json and prints every number.

Usage: python -I -m nbachallenge.run data/challenges data/gamelogs <section>...
Sections: claim1 (the hierarchical model), variants (checks 2-6, 8), kindalt (challenges without
a call type), accuracy, validation (check 7; reads data/player_ratings.csv), claim2 (the response to a failure), claim3 (unchallenged errors),
update (2026-27), appendix (review labels, instruments), checks19_22 (values, the reports' selection, the two truths, the cost of a
failure; needs variants and claim2), checks23_25 (what the success rate measures), check26 (stand-in head coaches), check27 (experience),
check28 (before and from 2023-24), checks29_31 (failure and success against a reference, persistence, the direction test), check32 (a published
miss), check36 (the response inside the hierarchical model), check37 (timeouts held on d' and c), check38 (observed minus optimal miss share;
needs check22), check39 (balance by previous outcome; season effects on d'), check40 (impulse balance; needs check19 and check22), check41
(which failures).
"""

import json
import sys
from dataclasses import replace
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
import polars as pl

from nbachallenge import accuracy as acc
from nbachallenge import appendix as ap
from nbachallenge import panel
from nbachallenge import data as d
from nbachallenge import opportunities as op
from nbachallenge import rejection as rj
from nbachallenge import l2m as l2
from nbachallenge import measures as ms
from nbachallenge import sdt, validation
from nbachallenge import value as vl
from nbachallenge import budget as bd

SEED = 20261130
SD_GRID = [0.01, 0.05, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.275, 0.3, 0.325, 0.35, 0.4, 0.5, 0.7]


def _clean(x):  # noqa: ANN001, ANN202 - JSON of numpy and polars values
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, pl.DataFrame):
        return x.to_dicts()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def save(out: Path, name: str, res: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(_clean(res), indent=1, default=str) + "\n", encoding="utf-8")
    print(f"wrote {out / name}.json", flush=True)


def counts(t: pl.DataFrame) -> dict:
    h, m, fa, cr = sdt.cells(t)
    return {"trials": t.height, "hit": h, "miss": m, "fa": fa, "cr": cr, "miss_share": m / max(h + m, 1), "coaches": t["coach_id"].n_unique(),
            "games": t["game_id"].n_unique()}


def fit_model(m: sdt.Model) -> dict:
    t0 = time.time()
    th, nll0 = m.fit()
    mu_d, mu_c, sd, sc, rho, delta, beta = m.unpack(th)
    lr_d, p_d = sdt.lr_sd(m, th, nll0, 2)
    lr_c, p_c = sdt.lr_sd(m, th, nll0, 3)
    return {"th": th, "nll": nll0, "loglik": -nll0, "mu_d": mu_d, "mu_c": mu_c, "sd_d": sd, "sd_c": sc, "rho": rho,
            "shifts": dict(zip(m.names[5:], th[5:])), "lr_sd_d": lr_d, "p_sd_d": p_d, "lr_sd_c": lr_c, "p_sd_c": p_c,
            "p_sd_d_half": sdt.boundary_p(lr_d)[1], "p_sd_c_half": sdt.boundary_p(lr_c)[1],
            "trials": len(m.y), "coaches": m.G, "incorrect": int((m.s > 0).sum()), "challenged": int(m.y.sum()), "seconds": time.time() - t0}


def show(lab: str, r: dict) -> None:
    print(f"  {lab}: trials {r['trials']}, coaches {r['coaches']}, incorrect {r['incorrect']}, challenged {r['challenged']}; loglik {r['loglik']:.2f}; "
          f"mu_d {r['mu_d']:.3f}, mu_c {r['mu_c']:.3f}; sd_d {r['sd_d']:.3f} (LR {r['lr_sd_d']:.2f}, p {r['p_sd_d']:.4f}); "
          f"sd_c {r['sd_c']:.3f} (LR {r['lr_sd_c']:.2f}, p {r['p_sd_c']:.4f}, half chi-square {r['p_sd_c_half']:.4f}); rho {r['rho']:+.3f} ({r['seconds']:.0f} s)", flush=True)


def lead(tr: pl.DataFrame) -> pl.DataFrame:
    return op.sample(tr, d.MAIN_SEASONS, timeout=True)


def beside(tr: pl.DataFrame) -> pl.DataFrame:
    return op.sample(tr, d.MAIN_SEASONS, timeout=False)


def fmt(r: dict, v: str) -> str:
    c, w = r[v]["correct"], r[v]["incorrect"]
    return f"{v}: correct {c[0]:+.3f} ({c[1]:.3f}, p {c[2]:.3f}), incorrect {w[0]:+.3f} ({w[1]:.3f}, p {w[2]:.3f}); n {r['n']}, incorrect calls {r['incorrect']}, mean {r['mean']:.3f}"


# sections


def claim1(tr: pl.DataFrame, out: Path) -> dict:
    print("\n===== Claim 1: hierarchical signal detection (lead: challenge and timeout held; beside: challenge held)")
    res = {}
    for lab, t in (("lead", lead(tr)), ("beside", beside(tr))):
        m = sdt.model(t)
        r = fit_model(m)
        show(lab, r)
        r["profile_sd_d"] = sdt.profile(m, r["th"], r["nll"], 2, SD_GRID)
        r["profile_sd_c"] = sdt.profile(m, r["th"], r["nll"], 3, SD_GRID)
        r["region_sd_d"], r["region_sd_c"] = sdt.region(r["profile_sd_d"]), sdt.region(r["profile_sd_c"])
        r["region_sd_d_271"], r["region_sd_c_271"] = sdt.region(r["profile_sd_d"], 2.706), sdt.region(r["profile_sd_c"], 2.706)
        print("  regions at 2.706 (one-sided 95% bound): sd_d", r["region_sd_d_271"], "sd_c", r["region_sd_c_271"])
        print("  profile sd_d:", [(v, round(x, 2)) for v, x in r["profile_sd_d"]], "95% region on the grid", r["region_sd_d"])
        print("  profile sd_c:", [(v, round(x, 2)) for v, x in r["profile_sd_c"]], "95% region on the grid", r["region_sd_c"])
        if lab == "lead":
            mu_d, mu_c, sd, sc = r["mu_d"], r["mu_c"], r["sd_d"], r["sd_c"]
            r["rates"] = {lab_: {"H": float(sdt.norm.cdf(dd / 2 - cc)), "F": float(sdt.norm.cdf(-dd / 2 - cc))} for lab_, dd, cc in
                          (("mean", mu_d, mu_c), ("d+1sd", mu_d + sd, mu_c), ("d-1sd", mu_d - sd, mu_c), ("c+1sd", mu_d, mu_c + sc), ("c-1sd", mu_d, mu_c - sc))}
            print("  rates at the reference cell:", r["rates"])
            ud, uc = m.posterior(r["th"])
            eb = pl.DataFrame({"coach_id": sdt.coach_ids(t).astype(np.int64), "d_eb": ud, "c_eb": uc,
                               "n_signal": np.bincount(m.g, weights=(m.s > 0).astype(float)), "n": np.bincount(m.g)})
            eb.write_csv(out / "coach_sdt_eb.csv")
            r["eb_sd"] = {"d": float(np.std(ud)), "c": float(np.std(uc)), "corr": float(np.corrcoef(ud, uc)[0, 1])}
            print("  empirical Bayes:", r["eb_sd"])
        res[lab] = r
    return res


def variants(tr: pl.DataFrame) -> dict:
    print("\n===== Checks 2-6 and 8: variants of the hierarchical model (lead sample)")
    # labels defined alike for every trial, so they cannot carry the decision: the coarse subtype (challenged plays from
    # the log's initial call); a missing difficulty counts as Observable (the label is nearly constant)
    t = lead(tr).with_columns(op.coarse_subtype(),
                              pl.when(pl.col("difficulty").is_null() | (pl.col("difficulty") == "Observable")).then(pl.lit("observable"))
                              .otherwise(pl.lit("other")).alias("diff_label"),
                              pl.col("margin").clip(-10, 10).alias("mg"), (pl.col("clock_sec") / 60).alias("minutes_left"))
    print("subtypes:", dict(t.group_by("subtype").len().sort("subtype").iter_rows()), "; difficulty:", dict(t.group_by("diff_label").len().iter_rows()))
    print("subtypes of challenged plays:", dict(t.filter(pl.col("challenged")).group_by("subtype").len().sort("subtype").iter_rows()))
    res: dict = {"2 difficulty labels": {"other": int((t["diff_label"] == "other").sum()), "missing": int(t["difficulty"].is_null().sum())}}
    base = fit_model(sdt.model(t))
    show("main", base)
    specs = {
        "2 subtype item effects on d' and c": dict(d_dummies=["subtype"], c_dummies=["subtype"]),
        "2 difficulty label on d' and c": dict(d_dummies=["diff_label"], c_dummies=["diff_label"]),
        "3 unequal variances, ratio 0.8": dict(ratio=0.8),
        "3 unequal variances, ratio 1.25": dict(ratio=1.25),
        "4 thresholds as choices (coach effect on the log likelihood-ratio threshold)": dict(threshold="choice"),
        "5 team shifts on c and d'": dict(d_dummies=["team"], c_dummies=["team"]),
        "5 team shifts on c only": dict(c_dummies=["team"]),
        "6 situation shifters on c (margin, minutes left, timeouts held)": dict(c_cols=["mg", "minutes_left", "to_left"]),
        "6 situation shifters on c without timeouts held": dict(c_cols=["mg", "minutes_left"]),
        "6 home games on d' and c": dict(d_cols=["at_home"], c_cols=["at_home"]),
    }
    for lab, kw in specs.items():
        r = fit_model(sdt.model(t, **kw))
        r["lr_vs_main"] = 2 * (base["nll"] - r["nll"]) if "ratio" not in kw and "threshold" not in kw else None
        r["df_vs_main"] = design_rank(sdt.model(t, **kw)) - design_rank(sdt.model(t)) if r["lr_vs_main"] is not None else None
        show(lab, r)
        if r["lr_vs_main"] is not None:
            print(f"    LR against the main model {r['lr_vs_main']:.2f} on {r['df_vs_main']} df (design rank; {len(r['th']) - len(base['th'])} added parameters)")
        if kw.get("threshold") == "choice":
            r["implied"] = {"sd_log_beta": r["sd_c"], "ratio_of_cost_at_plus_minus_1sd": float(np.exp(2 * r["sd_c"]))}
            print(f"    sd of the log threshold {r['sd_c']:.3f}: the cost of a failed challenge relative to a corrected call differs by a factor "
                  f"{np.exp(2 * r['sd_c']):.2f} between coaches one sd above and below the mean")
        res[lab] = r
    # check 33: timeouts held (one or two in the last two minutes) as a shifter of the threshold
    w, wo = res["6 situation shifters on c (margin, minutes left, timeouts held)"], res["6 situation shifters on c without timeouts held"]
    rates = t.group_by("to_left", "signal").agg(pl.len().alias("n"), pl.col("challenged").mean().alias("rate")).sort("signal", "to_left")
    res["33 timeouts held"] = {"c_shift_per_timeout": w["shifts"]["c:to_left"], "lr_1df": 2 * (wo["nll"] - w["nll"]), "rates": rates.rows()}
    print(f"\n  33 timeouts held: c shift per timeout {w['shifts']['c:to_left']:+.3f}, LR {2 * (wo['nll'] - w['nll']):.2f} on 1 df; "
          f"challenge rates (timeouts left, incorrect call, n, rate): {[(a, b, n, round(r, 3)) for a, b, n, r in rates.rows()]}")
    # check 5, symmetric: the same model with teams, or coach-team spells, as the grouping (same number of parameters)
    for lab, key in (("5 grouping by team instead of coach", pl.col("team")), ("5 grouping by coach-team spell", pl.col("coach_id").cast(pl.String) + "|" + pl.col("team"))):
        r = fit_model(sdt.model(t.with_columns(key.alias("coach_id"))))
        r["loglik_minus_main"] = r["loglik"] - base["loglik"]
        show(lab, r)
        print(f"    log-likelihood minus the coach grouping's {r['loglik_minus_main']:+.2f}")
        res[lab] = r
    # without the team-games whose head coach comes from the dated hiring and firing rows of Pro Sports Transactions (PST)
    r = fit_model(sdt.model(t.filter(pl.col("coach_path") != "pst")))
    show("without head coaches filled from PST", r)
    print(f"    trials {t.filter(pl.col('coach_path') != 'pst').height} of {t.height}")
    res["without head coaches filled from PST"] = r
    res["main"] = base
    rng = np.random.default_rng(SEED)
    obs = sdt.split_half(t, 200, rng)
    null = sdt.split_half_null(t, 200, 20, rng)
    m = sdt.model(t)
    th = base["th"]
    implied = {"fitted": [], "thresholds only": [], "skill sd 0.3": []}
    for _ in range(50):
        for lab, th_ in (("fitted", th), ("thresholds only", sdt.power_theta(th, 1e-4, 0.0)), ("skill sd 0.3", sdt.power_theta(th, 0.3, 0.0))):
            sim = m.simulate(th_, rng)
            implied[lab].append(sdt.split_half(t.with_columns(pl.Series("challenged", sim.y)), 20, rng))
    res["8 split-half covariances"] = obs
    res["8 null (coach labels permuted within season, 200 draws)"] = {k: {"p_ge": float(np.mean(np.array(v) >= obs[k])), "q95": float(np.quantile(v, 0.95)),
                                                                        "q05": float(np.quantile(v, 0.05)), "q025": float(np.quantile(v, 0.025)), "q975": float(np.quantile(v, 0.975))} for k, v in null.items()}
    res["8 model-implied (50 simulations each)"] = {lab: {k: float(np.mean([x[k] for x in v])) for k in obs} for lab, v in implied.items()}
    print("  8 split-half covariances (200 splits):", obs)
    print("  8 null:", res["8 null (coach labels permuted within season, 200 draws)"])
    print("  8 model-implied means:", res["8 model-implied (50 simulations each)"])
    print("  (thresholds only imply a positive covariance of hit and false-alarm rates across coaches; skill differences push it down)")
    return res


def accuracy(ch: pl.DataFrame, tg: pl.DataFrame, pn: pl.DataFrame, tr: pl.DataFrame, th: np.ndarray | None) -> dict:
    print("\n===== Claim 1 companions: accuracy against frequency (2019-20 to 2025-26)")
    rng = np.random.default_rng(SEED)
    c = acc.challenge_sample(ch, tg, d.MAIN_SEASONS)
    f = acc.frequency_sample(ch, tg, d.MAIN_SEASONS)
    res: dict = {"challenges": c.height, "coaches": c["coach_id"].n_unique(), "mean_success": float(c["y"].mean())}
    for g in ("coach_id", "team"):
        res[f"success_{g}"] = acc.hetero(*acc.group_stats(c, g)[:2])
        res[f"frequency_{g}"] = acc.hetero(*acc.group_stats(f, g)[:2])
    big = c.with_columns(pl.len().over("coach_id").alias("n_c")).filter(pl.col("n_c") >= 50)
    res["success_coach_50plus"] = acc.hetero(*acc.group_stats(big, "coach_id")[:2])
    cs = c.with_columns((pl.col("coach_id").cast(pl.String) + "_" + pl.col("season")).alias("cs"))
    res["success_coach_season"] = acc.hetero(*acc.group_stats(cs, "cs")[:2])
    res["power_coach"] = acc.power_q(c, "coach_id", "p", [0.02, 0.03, 0.04], 1000, rng)
    res["power_team"] = acc.power_q(c, "team", "p", [0.02, 0.03, 0.04], 1000, rng)
    res["season_corr_success"] = acc.season_corr(c, 2000, rng)
    res["season_corr_frequency"] = acc.season_corr(f, 2000, rng)
    res["at_threshold"] = acc.at_threshold(c, f, 2000, rng)
    tgp, cl = acc.coach_team_frames(pn, op.with_kind(ch), tg, d.MAIN_SEASONS)
    res["two_way_any"] = acc.two_way(tgp, "any_ch")
    res["two_way_n"] = acc.two_way(tgp, "n_ch")
    res["two_way_success"] = acc.two_way(cl, "y", ["ct"], ["late"])
    res["model_free"] = acc.model_free(lead(tr), 200, 300, rng, 200, th)
    for k, v in res.items():
        print(f"  {k}: {v}", flush=True)
    return res


def check7(inp: d.Inputs, tg: pl.DataFrame, ch: pl.DataFrame, rapm_path: Path, eb: pl.DataFrame) -> dict:
    print("\n===== Check 7: coaching quality net of roster strength")
    rng = np.random.default_rng(SEED)
    rapm, sha = validation.read_rapm(rapm_path)
    print(f"RAPM: {rapm_path} sha256 {sha}; seasons {sorted(rapm['season'].unique().to_list())}")
    seasons = d.MAIN_SEASONS
    mins = validation.minutes(inp, seasons)
    tgm = validation.team_margins(inp, seasons).join(tg.select(pl.col("game_id").alias("GAME_ID"), pl.col("team_id").alias("TEAM_ID"), "coach_id"),
                                                     on=["GAME_ID", "TEAM_ID"], how="left")
    f = acc.frequency_sample(ch, tg, seasons)
    freq = f.group_by("coach_id").agg((pl.col("y") - pl.col("p")).mean().alias("frequency"))
    other = eb.join(freq, on="coach_id", how="full", coalesce=True)
    res: dict = {"rapm_sha256": sha}
    for lab, prior in (("previous-season ratings (lead)", True), ("same-season ratings", False)):
        q, fit = validation.quality(tgm, validation.roster_index(mins, rapm, prior))
        cor = validation.correlations(q, other, ["c_eb", "d_eb", "frequency"], 2000, rng)
        res[lab] = {"fit": fit, "coaches": q.height, "sd_quality": float(q["quality"].std()), "correlations": cor}
        print(f"  {lab}: fit {fit}; coaches {q.height}, sd of quality {q['quality'].std():.2f} points per game; correlations {cor}")
    return res


def claim2(tr: pl.DataFrame, pn: pl.DataFrame, ch: pl.DataFrame, tg: pl.DataFrame, games: pl.DataFrame) -> dict:
    print("\n===== Claim 2: rejection and restraint (lead: challenge and timeout held)")
    rng = np.random.default_rng(SEED)
    el, el_b = rj.prepare(lead(tr)), rj.prepare(beside(tr))
    res: dict = {}

    def run(lab: str, r: dict, v: str = "prev_fail") -> None:
        res[lab] = r
        print(f"  {lab}: {fmt(r, v)}", flush=True)
    run("main", rj.lpm(el, ["prev_fail"]))
    # check 33: two timeouts held as a control, split by the call's correctness
    el2 = el.with_columns((pl.col("to_left") >= 2).cast(pl.Int64).alias("to2"))
    run("33 two timeouts held as a control", rj.lpm(el2, ["prev_fail", "to2"]))
    run("33 two timeouts held as a control, before 2023-24", rj.lpm(el2.filter(pl.col("season") < rj.ERA2), ["prev_fail", "to2"]))
    run("beside: challenge held (17/fixed choice 2)", rj.lpm(el_b, ["prev_fail"]))
    d2 = rj.prepare(lead(tr).filter(pl.col("fail_prev_game").is_not_null()).with_columns(pl.lit(True).alias("prev_won"))).with_columns(
        pl.col("fail_prev_game").cast(pl.Int64).alias("fpg"))
    run("fixed choice 3: any failure in the immediately previous game", rj.lpm(d2, ["fpg"]), "fpg")
    obs = el.filter(~(pl.col("signal") & ~pl.col("challenged")) | (pl.col("difficulty") == "Observable"))
    run("16 misses graded Observable only", rj.lpm(obs, ["prev_fail"]))
    run("9 no coach effects", rj.lpm(el, ["prev_fail"], fe=["season", "kind"]))
    lp = el.filter(pl.col("lead_won").is_not_null())
    r = rj.lpm(lp, ["prev_fail", "lead_fail"])
    res["9 placebo: next challenge's outcome, with the previous one"] = r
    print(f"  9 placebo: {fmt(r, 'lead_fail')} | {fmt(r, 'prev_fail')}")
    run("9 placebo alone", rj.lpm(lp, ["lead_fail"]), "lead_fail")
    opx = el.with_columns(pl.col("opp_prev_fail").is_null().cast(pl.Int64).alias("opp_none"), pl.col("opp_prev_fail").fill_null(0).alias("opp_prev_fail0"))
    r = rj.lpm(opx, ["prev_fail", "opp_prev_fail0"], extra=["opp_none"])
    res["10 opponent failed in the game of the own previous challenge"] = r
    print(f"  10 opponent previous game: {fmt(r, 'opp_prev_fail0')} | {fmt(r, 'prev_fail')}")
    r = rj.lpm(el, ["prev_fail", "opp_fail_now", "opp_won_now"])
    res["10 opponent failed or won earlier in this game"] = r
    print(f"  10 opponent earlier in this game: {fmt(r, 'opp_fail_now')} | {fmt(r, 'opp_won_now')}")
    run("11 margin (clipped, squared, ahead) and seconds left", rj.lpm(el, ["prev_fail"], num=["ot", "mg", "mg2", "ahead", "clock_sec"]))
    run("11 |margin| <= 3", rj.lpm(el.filter(pl.col("margin").abs() <= 3), ["prev_fail"], num=["ot", "mg", "clock_sec"]))
    r = rj.lpm(el, ["prev_fail", "at_home"])
    run("11 home games", r)
    print(f"  11 home games: {fmt(r, 'at_home')}")
    res["11 challenge rates at home"] = (lead(tr).group_by("at_home", "signal").agg(pl.len().alias("n"), pl.col("challenged").mean().alias("rate"))
                                         .sort("signal", "at_home").rows())
    print("  11 challenge rates (home, incorrect call, n, rate):", res["11 challenge rates at home"])
    run("12 before 2023-24", rj.lpm(el.filter(pl.col("season") < rj.ERA2), ["prev_fail"]))
    run("12 from 2023-24", rj.lpm(el.filter(pl.col("season") >= rj.ERA2), ["prev_fail"]))
    r = rj.by_gap(el)
    res["13 by games since the previous challenge"] = r
    for v in ("pf_g1", "pf_g23", "pf_g4"):
        print(f"  13 gap: {fmt(r, v)}")
    for lab, x in (("lead", el), ("beside", el_b), ("before 2023-24", el.filter(pl.col("season") < rj.ERA2)), ("from 2023-24", el.filter(pl.col("season") >= rj.ERA2))):
        b = rj.by_previous(x, 999, rng)
        res[f"rates by previous outcome, {lab}"] = b
        print(f"  rates by previous outcome, {lab} (failure minus success, coach bootstrap):", b["diff"])
        print(b["table"])
    # full-game panel
    f = rj.full_game(pn, d.MAIN_SEASONS)
    pp = f.filter(pl.col("prev_won").is_not_null())
    res["full-game baseline"] = rj.next_game(pp, ["prev_fail"])
    res["10 full-game opponent (both challenged)"] = rj.opponent_next_game(pp)  # previous challenge in the immediately previous game
    res["9 full-game placebo"] = rj.next_game(pp.filter(pl.col("lead_fail").is_not_null()), ["prev_fail", "lead_fail"])
    res["13 lags 1-5"] = rj.lags(f)
    for k in ("full-game baseline", "10 full-game opponent (both challenged)", "9 full-game placebo"):
        print(f"  {k}: {res[k]}")
    for x in res["13 lags 1-5"]:
        print(f"  13 lag {x['lag']}: failure minus success {x['diff'][0]:+.3f} ({x['diff'][1]:.3f}); n {x['n']}")
    res["next challenges' accuracy"] = rj.next_accuracy(op.with_kind(ch), tg, pn, d.MAIN_SEASONS)
    print("  next challenges' accuracy:", res["next challenges' accuracy"])
    # cost
    gv = rj.game_values(games.filter(pl.col("season").is_in(d.MAIN_SEASONS)))
    main = res["main"]["prev_fail"]
    post = el.filter(pl.col("prev_fail") == 1)
    res["14 cost"] = rj.cost(main["incorrect"][:2], main["correct"][:2], post, gv["ftp"], gv["ppp"], gv["win_slope"]) | {"values": gv}
    print("  14 cost:", res["14 cost"])
    return res


def claim3(tr: pl.DataFrame) -> dict:
    print("\n===== Claim 3: unchallenged errors")
    res: dict = {}
    for lab, t in (("lead: challenge and timeout held", lead(tr)), ("17 challenge held", beside(tr))):
        c = counts(t)
        c["by_season"] = t.group_by("season").agg(*[e.sum().alias(n) for n, e in (
            ("hit", pl.col("signal") & pl.col("challenged")), ("miss", pl.col("signal") & ~pl.col("challenged")),
            ("fa", ~pl.col("signal") & pl.col("challenged")), ("cr", ~pl.col("signal") & ~pl.col("challenged")))]).sort("season")
        res[lab] = c
        print(f"  {lab}: {({k: v for k, v in c.items() if k != 'by_season'})}")
        print(c["by_season"])
    t = lead(tr)
    misses = t.filter(pl.col("signal") & ~pl.col("challenged"))
    res["16 difficulty of misses"] = dict(misses.group_by(pl.col("difficulty").fill_null("none")).len().iter_rows())
    res["misses by call type"] = dict(misses.group_by(pl.col("call_type").fill_null("none")).len().sort("len", descending=True).head(10).iter_rows())
    obs_only = t.filter(~(pl.col("signal") & ~pl.col("challenged")) | (pl.col("difficulty") == "Observable"))
    res["16 Observable misses only"] = counts(obs_only)
    print("  16:", res["16 difficulty of misses"], res["16 Observable misses only"])
    tl = t.with_columns((pl.col("period") >= 5).cast(pl.Int64).alias("ot"), pl.col("margin").abs().alias("absm"))
    r = rj.lpm(tl, ["pen_foul", "busy2", "last30", "behind"], num=["ot", "absm"], wrong_by_kind=True)
    res["18 conditions, wrong x kind"] = r
    for v in ("pen_foul", "busy2", "last30", "behind"):
        print(f"  18: {fmt(r, v)}")
    res["18 shares"] = {k: float(tl[k].mean()) for k in ("pen_foul", "busy2", "last30", "behind")}
    return res


ERA2_START = "2023-24"


def response_columns(t: pl.DataFrame) -> pl.DataFrame:
    """prev_fail and lead_fail (the placebo: the outcome of the coach's next challenge) split by era: _early before
    2023-24, _late from it."""
    early = (pl.col("season") < ERA2_START).cast(pl.Float64)
    return t.with_columns(*[(pl.col(v).cast(pl.Float64) * w).alias(f"{v}_{lab}") for v in ("prev_fail", "lead_fail")
                            for lab, w in (("early", early), ("late", 1 - early))])


def response_model(tr: pl.DataFrame) -> dict:
    """Check 36: the response to a rejection inside the hierarchical model.
    Lead trials after a previous challenge this season; the previous failure shifts c and d', by era, with season
    effects on d' as well as c; the placebo adds the failure of the coach's next challenge (trials with one), by era.
    Standard errors from the observed information (sdt.shift_se); each era's shift of c is also tested by likelihood
    ratio (1 df)."""
    print("\n===== Check 36: the response to a rejection inside the hierarchical model (shifts of c and d' by era; placebo)")
    t = response_columns(rj.prepare(lead(tr)))
    specs = {"all seasons": (["prev_fail"], t),
             "by era": (["prev_fail_early", "prev_fail_late"], t),
             "by era with the placebo": (["prev_fail_early", "prev_fail_late", "lead_fail_early", "lead_fail_late"],
                                         t.filter(pl.col("lead_fail").is_not_null()))}
    res: dict = {}
    for lab, (cols, x) in specs.items():
        t0 = time.time()
        m = sdt.model(x, d_cols=cols, c_cols=cols, d_dummies=["season"])
        th, nll0 = m.fit()
        se = sdt.shift_se(m, th)
        est = dict(zip(m.names, th))
        r = {"trials": x.height, "coaches": m.G, "loglik": -nll0, "sd_d": float(np.exp(th[2])), "sd_c": float(np.exp(th[3])), "shifts": {}}
        for v in cols:
            for side in ("c", "d"):
                k = f"{side}:{v}"
                r["shifts"][k] = {"est": float(est[k]), "se": se[k]}
            if v.startswith("prev_fail") or v.startswith("lead_fail"):
                k = m.names.index(f"c:{v}")
                lr = max(2 * (sdt.restricted_nll(m, th, {k: 0.0}) - nll0), 0.0)
                r["shifts"][f"c:{v}"] |= {"lr": lr, "p": float(sdt.chi2.sf(lr, 1))}
        print(f"  {lab}: trials {r['trials']}, coaches {r['coaches']}, sd_d {r['sd_d']:.3f}, sd_c {r['sd_c']:.3f} ({time.time() - t0:.0f} s)")
        for k, v in r["shifts"].items():
            extra = f", LR {v['lr']:.2f}, p {v['p']:.4f}" if "lr" in v else ""
            print(f"    {k}: {v['est']:+.3f} ({v['se']:.3f}{extra})", flush=True)
        res[lab] = r
    return res


def kind_alt(tr: pl.DataFrame) -> dict:
    """The typing of untyped window challenges: the lead sample types them from the L2M row at their clock; beside it,
    typed challenges only, the untyped ones all
    counted as fouls, and the lead sample without 2023-24."""
    print("\n===== Untyped window challenges: typed only, all as fouls, without 2023-24 (lead types them from the L2M row)")
    base = lead(tr)
    as_foul = tr.with_columns(pl.when(pl.col("kind").is_in(["foul", "oob"]) | pl.col("kind_l2m").is_not_null()).then(pl.col("kind"))
                              .otherwise(pl.lit("foul")).alias("kind"))
    variants = {"typed only": op.sample(tr, d.MAIN_SEASONS, timeout=True, kind_col="kind"),
                "untyped as fouls": op.sample(as_foul, d.MAIN_SEASONS, timeout=True),
                "without 2023-24": base.filter(pl.col("season") != "2023-24")}
    res = {"lead_untyped_left": int(tr.filter(pl.col("coach_id").is_not_null() & pl.col("season").is_in(d.MAIN_SEASONS) & pl.col("ch_left")
                                              & (pl.col("to_left") >= 1) & pl.col("challenged") & ~pl.col("kind").is_in(["foul", "oob"])
                                              & pl.col("kind_l2m").is_null()).height)}
    print("  untyped window challenges left out of the lead sample:", res["lead_untyped_left"])
    for lab, t in variants.items():
        r = {"counts": counts(t), "added": t.height - base.height, "model": fit_model(sdt.model(t)), "lpm": rj.lpm(rj.prepare(t), ["prev_fail"]),
             "by_season": t.group_by("season").agg((pl.col("signal") & pl.col("challenged")).sum().alias("hit"), pl.len().alias("trials")).sort("season")}
        print(f"  {lab}:", r["counts"], "trials relative to the lead", r["added"])
        print(r["by_season"])
        show(lab, r["model"])
        print("  " + fmt(r["lpm"], "prev_fail"))
        res[lab] = r
    return res


def appendix(inp: d.Inputs, ch: pl.DataFrame, tg: pl.DataFrame, draws: int = 20) -> dict:
    """The outcome-bias tests, the review labels and the instruments (check 15) on the pipeline's tables; the
    cross-fitted p depends on the fold draw, so the outcome-bias tests are also summarized over `draws` fold draws."""
    print("\n===== Appendix: claim 4 (outcome bias, review labels) and check 15 (instruments tried)")
    ctx = ap.context(inp, ch)
    pn = panel.with_week(panel.coach_games(op.with_kind(ch), tg))
    feat0 = ap.features(ch, tg, ctx)

    def panel_for(seed: int) -> tuple[pl.DataFrame, dict]:
        pred, diag = ap.ex_ante(feat0, np.random.default_rng(seed))
        feat = feat0.join(pred, on="cid", how="left").with_columns(ap.outcome_type())
        last = ap.last_in_game(ap.leave_game_out(op.with_kind(feat)), tg, ["won", "p", "ct", "otype", "lo_fail", "lo_n"]).rename({"won": "won_check"})
        return ap.with_previous(pn, last, d.MAIN_SEASONS), diag
    f, diag = panel_for(SEED)
    res: dict = {"ex_ante": diag, "outcome_bias": ap.outcome_bias(f), "review_labels": ap.review_labels(f), "instruments": ap.instruments(f)}
    draws_out = []
    for s in range(draws):
        fs, dg = panel_for(SEED + 1 + s)
        ob = ap.outcome_bias(fs)
        draws_out.append({"auc": dg.get("auc"), "high_minus_low": ob.get("high_minus_low"), "equality": ob.get("equality")})
    res["fold_draws"] = draws_out
    for k, v in res.items():
        print(f"  {k}: {v}", flush=True)
    return res


def check41(inp: d.Inputs, ch: pl.DataFrame, tg: pl.DataFrame, draws: int = 100) -> dict:
    """Check 41: which failures are followed by fewer challenges in the next game. By the predicted
    chance of the failed challenge (averaged over `draws` fold draws): every challenge, fouls and out-of-bounds calls
    apart, with the extended predictor, with a prediction from earlier seasons, by era, and beside the challenge's
    timing; by its timing; each with the placebo of the coach's challenge in the NEXT game."""
    print("\n===== Check 41: which failures are followed by fewer challenges")
    pn = panel.with_week(panel.coach_games(op.with_kind(ch), tg))
    feat = ap.with_extra(ap.features(ch, tg, ap.context(inp, ch)), d.officials(inp), ap.foul_context(inp, ch))
    seeds = [SEED + s for s in range(draws)]
    p, dg = ap.mean_prediction(feat, seeds)
    px, dgx = ap.mean_prediction(feat, seeds, [*ap.NUMS, *ap.EXTRA_NUMS])
    fx = (feat.join(p, on="cid", how="left").join(px.rename({"p": "p_ext"}), on="cid", how="left")
          .join(ap.forward_prediction(feat).rename({"p": "p_fwd"}), on="cid", how="left").with_columns(ap.season_rank()))
    cols = ["won", "p", "p_rank", "p_ext", "p_fwd", "ct", "late"]
    last = ap.last_in_game(op.with_kind(fx), tg, cols)
    f = ap.with_previous(pn, last.rename({"won": "won_check"}), d.MAIN_SEASONS)
    g = f.filter(pl.col("gap") == 1)
    foul, oob = g.filter(pl.col("prev_ct") == "foul"), g.filter(pl.col("prev_ct") == "oob")
    q = ap.next_challenge(f, pn, last)
    qf = q.filter(pl.col("next_ct") == "foul")
    mod = feat.join(ap.forward_prediction(feat), on="cid", how="inner").filter(pl.col("p").is_not_null())
    res: dict = {"prediction": {**dg, "auc_extended": dgx["auc"], "auc_forward": ap.auc(mod["y"].to_numpy(), mod["p"].to_numpy())},
                 "all": ap.by_tercile(g, "prev_fail", "prev_p"), "fouls": ap.by_tercile(foul, "prev_fail", "prev_p"), "out of bounds": ap.by_tercile(oob, "prev_fail", "prev_p"),
                 "fouls, extended predictor": ap.by_tercile(foul, "prev_fail", "prev_p_ext"), "fouls, earlier seasons": ap.by_tercile(foul, "prev_fail", "prev_p_fwd"),
                 "fouls, before 2023-24": ap.by_tercile(foul.filter(pl.col("season") < "2023-24"), "prev_fail", "prev_p"),
                 "fouls, from 2023-24": ap.by_tercile(foul.filter(pl.col("season") >= "2023-24"), "prev_fail", "prev_p"),
                 "fouls, placebo": ap.by_tercile(qf, "next_fail", "next_p"),
                 "all, within season": ap.by_tercile(g, "prev_fail", "prev_p_rank"), "fouls, within season": ap.by_tercile(foul, "prev_fail", "prev_p_rank"),
                 "all, slope within season beside timing": ap.by_chance(g, "prev_fail", "prev_p_rank", ["prev_late"]),
                 "against no challenge": ap.against_none(f),
                 "all, slope": ap.by_chance(g, "prev_fail", "prev_p"), "fouls, slope": ap.by_chance(foul, "prev_fail", "prev_p"),
                 "fouls, slope beside timing": ap.by_chance(foul, "prev_fail", "prev_p", ["prev_late"]),
                 "timing": ap.by_timing(g, "prev_fail", "prev_late"), "timing, fouls": ap.by_timing(foul, "prev_fail", "prev_late"),
                 "timing, before 2023-24": ap.by_timing(g.filter(pl.col("season") < "2023-24"), "prev_fail", "prev_late"),
                 "timing, from 2023-24": ap.by_timing(g.filter(pl.col("season") >= "2023-24"), "prev_fail", "prev_late"),
                 "timing, placebo": ap.by_timing(q, "next_fail", "next_late")}
    for k, v in res.items():
        print(f"  {k}: {v}", flush=True)
    return res


def update(tr: pl.DataFrame) -> dict:
    print("\n===== 2026-27 update (appendix): all seasons, challenge and timeout held")
    t = op.sample(tr, d.SEASONS, timeout=True)
    res = {"counts": counts(t), "counts_2026_27": counts(t.filter(pl.col("season") == "2026-27")), "model": fit_model(sdt.model(t)),
           "lpm": rj.lpm(rj.prepare(t), ["prev_fail"])}
    print(res["counts"], res["counts_2026_27"])
    show("model", res["model"])
    print("  " + fmt(res["lpm"], "prev_fail"))
    return res


KEY4 = "4 thresholds as choices (coach effect on the log likelihood-ratio threshold)"
L_GRID = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5]


def _choice_inputs(t: pl.DataFrame, out: Path, gv: dict, possession: bool) -> dict:
    """Arrays of the thresholds-as-choices fit (check 4) on the lead trials: s, D, log beta of the mean coach, G, odds."""
    v = json.loads((out / "variants.json").read_text())[KEY4]
    m = sdt.model(t, threshold="choice")
    th = np.array(v["th"])
    nll = m.nll(th)
    if abs(nll + v["loglik"]) > 1e-6:
        raise SystemExit(f"check-4 fit not reproduced: nll {nll} against {-v['loglik']}")
    mu_d, mu_b, _, sd_b, _, delta, beta = m.unpack(th)
    pi1 = vl.base_rates(t)
    return {"s": m.s, "D": mu_d + m.xd @ delta, "B0": mu_b + m.xc @ beta, "sd_b": float(sd_b), "odds0": (1 - pi1) / pi1,
            "G": vl.call_values(t, gv["ftp"], gv["ppp"], possession), "ts": t.select("team", "season").n_unique()}


def design_rank(m: sdt.Model) -> int:
    """Identifiable shifters of a model: the numerical rank of [1, xd] plus that of [1, xc] (an indicator duplicated in a dummy set adds a parameter but no dimension)."""
    one = np.ones((m.xd.shape[0], 1))
    return int(np.linalg.matrix_rank(np.hstack([one, m.xd]))) + int(np.linalg.matrix_rank(np.hstack([one, m.xc])))


def window_calls(tr: pl.DataFrame) -> pl.DataFrame:
    """Every window call of the main seasons with a head coach, a known kind and a timeout held, whether or not the
    coach still held a challenge (the budget's sequences; the lead sample is its rows with ch_left)."""
    tr = tr.with_columns(pl.when(pl.col("kind").is_in(["foul", "oob"])).then(pl.col("kind")).otherwise(pl.col("kind_l2m")).alias("kind"))
    return tr.filter(pl.col("coach_id").is_not_null() & pl.col("season").is_in(d.MAIN_SEASONS) & pl.col("kind").is_in(["foul", "oob"]) & (pl.col("to_left") >= 1))


def _budget_inputs(tr: pl.DataFrame, out: Path, gv: dict) -> dict:
    """The budget's team-game sequences (budget.pack) with the thresholds-as-choices fit of check 4: per call the mean
    coach's skill D and log threshold B, G and the season x kind share of incorrect calls in the lead sample; the
    state the coach actually held (-1 none, 0 first or only, 1 second); and the fit's position of the skill
    parameters, for draws."""
    t = lead(tr)
    w = window_calls(tr)
    if w.filter(pl.col("ch_left")).height != t.height:
        raise SystemExit("window calls with a challenge held do not reproduce the lead sample")
    v = json.loads((out / "variants.json").read_text())[KEY4]
    th = np.array(v["th"])
    m0, m = sdt.model(t, threshold="choice"), sdt.model(w, threshold="choice")
    if m.xd.shape[1] != m0.xd.shape[1] or m.xc.shape[1] != m0.xc.shape[1]:
        raise SystemExit("window design does not match the lead fit")
    mu_d, mu_b, _, sd_b, _, delta, beta = m0.unpack(th)
    rates = t.group_by("season", "kind").agg(pl.col("signal").cast(pl.Float64).mean().alias("q"))
    wq = w.with_row_index("_r").join(rates, on=["season", "kind"], how="left").sort("_r")
    D, B = mu_d + m.xd @ delta, mu_b + m.xc @ beta
    G = vl.call_values(w, gv["ftp"], gv["ppp"], False)
    g = bd.pack(w, D, G, wq["q"].to_numpy())
    post = (w["season"] >= bd.ERA2).to_numpy()
    state = np.where(~w["ch_left"].to_numpy(), -1, np.where(post & (w["n_prior"].to_numpy() >= 1), 1, 0))
    return {"w": w, "g": g, "D": D, "B": bd.grid(g, B), "Brow": B, "G": G, "sd_b": float(sd_b), "state": bd.grid(g, state.astype(float), -1).astype(int),
            "m": m, "th": th, "m0": m0, "t": t}


def check19(tr: pl.DataFrame, out: Path) -> dict:
    print("\n===== Check 19: what thresholds and skill are worth (thresholds-as-choices fit of check 4; per team-season)")
    t = lead(tr)
    gv = json.loads((out / "claim2.json").read_text())["14 cost"]["values"]
    sd_d_est = float(json.loads((out / "claim1.json").read_text())["lead"]["sd_d"])  # main model's SD of skill
    res: dict = {"values": gv, "sd_skill_estimate": sd_d_est}
    for lab, possession in (("lead: corrected foul 2 x FT%", False), ("beside: corrected foul 2 x FT% + a possession", True)):
        a = _choice_inputs(t, out, gv, possession)
        s, D, B0, G, odds0, ts, sd_b = a["s"], a["D"], a["B0"], a["G"], a["odds0"], a["ts"], a["sd_b"]
        L_imp = vl.implied_cost(G, B0, odds0)
        r: dict = {"implied_cost_mean": float(L_imp.mean()), "implied_cost_median": float(np.median(L_imp)), "implied_share_of_G": float(np.mean(L_imp / G)),
                   "implied_cost_by_kind": {k: float(L_imp[t["kind"].to_numpy() == k].mean()) for k in ("foul", "oob")},
                   "factor_per_sd": float(np.exp(sd_b)), "factor_plus_minus_1sd": float(np.exp(2 * sd_b)), "sd_b": sd_b, "team_seasons": ts}
        p = vl.p_challenge(s, D, B0, sd_b)
        r["expected"] = {"hits": float(p[s > 0].sum()), "false_alarms": float(p[s < 0].sum())}
        p0 = vl.p_challenge(s, D, B0)
        r["no_dispersion"] = {"hits": float(p0[s > 0].sum()), "false_alarms": float(p0[s < 0].sum()),
                              "net_points_change_per_ts": (vl.net_value(s, D, B0, G, L_imp) - vl.net_value(s, D, B0, G, L_imp, sd_b)) / ts}
        print(f"  {lab}: implied cost of a failed challenge mean {r['implied_cost_mean']:.3f}, median {r['implied_cost_median']:.3f} points "
              f"({r['implied_share_of_G']:.3f} of a corrected call), by kind {r['implied_cost_by_kind']}; x{r['factor_per_sd']:.2f} per sd of the threshold")
        print(f"    expected hits {r['expected']['hits']:.1f}, false alarms {r['expected']['false_alarms']:.1f}; all coaches at the mean threshold: "
              f"hits {r['no_dispersion']['hits']:.1f}, false alarms {r['no_dispersion']['false_alarms']:.1f}, net points {r['no_dispersion']['net_points_change_per_ts']:+.4f} per team-season")
        rows = []
        for Lname, L in [("implied", L_imp)] + [(f"{x:.2f}", x) for x in L_GRID]:
            thr = vl.coach_value_sd(s, D, B0, G, L, sd_b, "threshold") / ts
            sk = {str(x): vl.coach_value_sd(s, D, B0, G, L, x, "skill") / ts for x in (0.1, 0.25, 0.3)}
            sk["estimate"] = vl.coach_value_sd(s, D, B0, G, L, sd_d_est, "skill") / ts
            be = vl.break_even_sd(s, D, B0, G, L, thr * ts)
            Lopt = L_imp if Lname == "implied" else np.full(s.size, L)
            gain = (vl.net_value(s, D, vl.optimal_logb(G, Lopt, odds0), G, L) - vl.net_value(s, D, B0, G, L, sd_b)) / ts
            row = {"L": Lname, "sd_value_threshold": thr, "sd_value_skill": sk, "break_even_sd_skill": be, "gain_optimal_per_ts": gain}
            rows.append(row)
            print(f"    L {Lname}: SD across coaches of value per team-season from thresholds (sd {sd_b:.3f}) {thr:.4f}; from skill at sd {sd_d_est:.3f} (estimate) / 0.10 / 0.25 / 0.30: "
                  f"{sk['estimate']:.4f} / {sk['0.1']:.4f} / {sk['0.25']:.4f} / {sk['0.3']:.4f}; break-even sd of skill {be:.3f}; "
                  f"gain if every coach used the optimal threshold {gain:+.4f}")
        r["by_cost"] = rows
        res[lab] = r
    return res


def check20(inp: d.Inputs, tr: pl.DataFrame, ch: pl.DataFrame, games: pl.DataFrame) -> dict:
    print("\n===== Check 20: does a successful challenge decide whether a game has an L2M report? (seasons 2019-20 to 2025-26)")
    sc = []
    for s in d.MAIN_SEASONS:
        x = (d.pbp(inp, s).select("game_id", "order_index", "period", "sec", pl.col("score_home").cast(pl.Int64, strict=False).alias("sh"),
                                  pl.col("score_away").cast(pl.Int64, strict=False).alias("sa")).collect()
             .sort("game_id", "order_index").with_columns(pl.col("sh", "sa").forward_fill().over("game_id").fill_null(0)))
        sc.append(x.select("game_id", "period", "sec", "sh", "sa"))
    q = op.qualification(pl.concat(sc), ch.select("game_id", "period", "sec", "won"))
    l2m_games = set(games.filter(pl.col("season").is_in(d.MAIN_SEASONS))["game_id"].to_list())
    q = q.with_columns(pl.col("game_id").is_in(list(l2m_games)).alias("has_report"))
    tab = q.group_by("has_report", "qualifies").len().sort("has_report", "qualifies").rows()
    t = lead(tr)
    drop = q.filter(pl.col("has_report") & pl.col("may_depend"))["game_id"]
    keep = t.filter(~pl.col("game_id").is_in(drop.implode()))
    res = {"report_by_rule": tab, "games": q.height, "with_report": int(q["has_report"].sum()),
           "may_depend_with_report": int(drop.len()), "may_depend_without_report": int(q.filter(~pl.col("has_report") & pl.col("may_depend")).height),
           "lead_trials_dropped": t.height - keep.height, "counts_without": counts(keep), "model_without": fit_model(sdt.model(keep))}
    print(f"  games {res['games']}, with a report {res['with_report']}; report x criterion (has_report, qualifies, n): {tab}")
    print(f"  games whose report may depend on a successful window challenge: {res['may_depend_with_report']} with a report, "
          f"{res['may_depend_without_report']} without; lead trials in the former {res['lead_trials_dropped']}")
    show("claim 1 without those games", res["model_without"])
    return res


def check21(tr: pl.DataFrame, ch: pl.DataFrame, l2m_rows: pl.DataFrame) -> dict:
    print("\n===== Check 21: L2M grade of the challenger's row against the replay ruling (differential verification)")
    rows = l2m_rows.filter(pl.col("season").is_in(d.MAIN_SEASONS))
    cand, _ = l2.challengeable(rows)
    c = op.with_kind(ch).filter(pl.col("game_id").is_in(rows["game_id"].unique().implode())).select("game_id", "season", "period", "sec", "team", "won", "kind")
    g = op.grade_agreement(cand, c)
    lead_ch = lead(tr).filter(pl.col("challenged")).select("game_id", "period", pl.col("clock_sec").alias("csec"), pl.col("team").alias("cteam"))
    gl = g.join(lead_ch, on=["game_id", "period", "csec", "cteam"], how="semi")
    res = {"all_window_challenges": op.agreement_summary(g), "lead_challenges": op.agreement_summary(gl),
           "grades_lead": dict(gl.group_by("won", "rating").len().sort("won", "rating").select(pl.concat_str(pl.col("won").cast(pl.String), pl.col("rating").fill_null("none"), separator="/"), "len").iter_rows())}
    print("  all window challenges in L2M games:", res["all_window_challenges"].rows(named=True))
    print("  lead-sample challenges:", res["lead_challenges"].rows(named=True))
    print("  lead-sample (won/grade): ", res["grades_lead"])
    return res


def _all_games_at_200(inp: d.Inputs, ch: pl.DataFrame) -> pl.DataFrame:
    """Every regular-season game at the 4th's 2:00: the home margin, the timeouts held (home minus visitors), and the home win."""
    out = []
    for sn in d.MAIN_SEASONS:
        p = d.pbp(inp, sn)
        teams = d.pbp_teams(p)
        sc = p.select("game_id", "order_index", "period", "sec", pl.col("score_home").cast(pl.Int64, strict=False).alias("sh"),
                      pl.col("score_away").cast(pl.Int64, strict=False).alias("sa")).collect()
        fin = op.final_scores(sc, p.select("game_id", "is_free_throw", "period", "sec", "description",
                                           pl.col("possession_number").cast(pl.Int64, strict=False).alias("poss")).collect()).select("game_id", "sh", "sa")
        f = pl.concat([teams.select("game_id", pl.col("home").alias("team"), pl.lit("h").alias("side")), teams.select("game_id", pl.col("away").alias("team"), pl.lit("v").alias("side"))])
        f = f.with_row_index("tid").with_columns(pl.lit(4).alias("period"), pl.lit(120.0).alias("clock_sec"))
        held = op.timeouts_left(f, op.refunded(op.timeout_rows(p, teams, teams["game_id"].to_list()), op.with_kind(ch))).pivot(on="side", index="game_id", values="to_left")
        m = op.margin_at(f.filter(pl.col("side") == "h"), op.score_keys(sc), teams).select("game_id", "margin")
        out.append(held.join(m, on="game_id").join(fin, on="game_id"))
    return pl.concat(out).select("game_id", "margin", (pl.col("h") - pl.col("v")).alias("to_diff"), (pl.col("sh") > pl.col("sa")).cast(pl.Float64).alias("home_win"))


def check22(inp: d.Inputs, tr: pl.DataFrame, out: Path, games: pl.DataFrame, ch: pl.DataFrame) -> dict:
    print("\n===== Check 22: the cost of a failed challenge valued outside the challenge decisions")
    t = lead(tr)
    gv = json.loads((out / "claim2.json").read_text())["14 cost"]["values"]
    a = _choice_inputs(t, out, gv, False)
    s, D, B0, G, odds0, ts, sd_b = a["s"], a["D"], a["B0"], a["G"], a["odds0"], a["ts"], a["sd_b"]
    L_imp = vl.implied_cost(G, B0, odds0)
    p = vl.p_challenge(s, D, B0, sd_b)
    e = np.where(s > 0, p * G, -p * L_imp)
    ov = vl.option_value(t.select("game_id", "team", "period", "clock_sec").with_columns(pl.Series("e", e)))
    # timeouts held at the 4th's 2:00, home minus visitors, in the L2M games
    g = games.filter(pl.col("season").is_in(d.MAIN_SEASONS))
    to = []
    for sn in d.MAIN_SEASONS:
        p_ = d.pbp(inp, sn).filter(pl.col("game_id").is_in(g["game_id"].implode()))
        to.append(op.timeout_rows(p_, d.pbp_teams(p_), g["game_id"].to_list()))
    frame = pl.concat([g.select("game_id", pl.col("home").alias("team"), pl.lit("h").alias("side")), g.select("game_id", pl.col("away").alias("team"), pl.lit("v").alias("side"))])
    frame = frame.with_row_index("tid").with_columns(pl.lit(4).alias("period"), pl.lit(120.0).alias("clock_sec"))
    held = op.timeouts_left(frame, op.refunded(pl.concat(to), op.with_kind(ch)))
    wide = held.pivot(on="side", index="game_id", values="to_left")
    df = (g.join(wide, on="game_id").with_columns((pl.col("h") - pl.col("v")).alias("to_diff"), pl.col("home_margin_200").clip(-10, 10).alias("m200"),
                                                   (pl.col("sh") > pl.col("sa")).cast(pl.Float64).alias("home_win")))
    b, se, n = vl.timeout_win(df)
    T = b / gv["win_slope"]
    at, ase, an = vl.timeout_points(_all_games_at_200(inp, ch))
    print(f"  the same from a logit on all games with a margin of ten or fewer at 2:00: {at:+.3f} points (se {ase:.3f}; {at - 1.96 * ase:+.3f} to {at + 1.96 * ase:+.3f}), n {an}")
    V = float(ov.mean())
    L_ext = T + V
    res = {"option_value_mean": V, "option_value_challenged": float(ov.filter(t["challenged"]).mean()), "timeout_win_prob": b, "timeout_win_se": se, "games": n,
           "all games, logit": {"points": at, "se": ase, "ci": (at - 1.96 * ase, at + 1.96 * ase), "games": an},
           "timeout_points": T, "timeout_points_ci": ((b - 1.96 * se) / gv["win_slope"], (b + 1.96 * se) / gv["win_slope"]),
           "implied_cost_mean": float(L_imp.mean()), "implied_timeout_points": float(L_imp.mean()) - V, "observed_miss_share": 1 - float(t.filter(pl.col("signal"))["challenged"].mean())}
    print(f"  option value of still holding the challenge (later expected values, same team-game; upper bound): mean {V:.4f} points over the trials, {res['option_value_challenged']:.4f} at challenges")
    print(f"  a timeout held at the 4th's 2:00 (home minus visitors) and the home win, margin fixed effects: {b:+.4f} ({se:.4f}), n {n}; "
          f"{T:+.3f} points ({res['timeout_points_ci'][0]:+.3f} to {res['timeout_points_ci'][1]:+.3f}) at {gv['win_slope']:.4f} wins per point (an association)")
    print(f"  the thresholds imply a failed challenge costs {res['implied_cost_mean']:.3f} points, so a timeout worth about {res['implied_timeout_points']:.3f}")
    for lab, L in (("external (timeout + option value)", max(L_ext, 1e-3)), ("ci low", max(res["timeout_points_ci"][0] + V, 1e-3)), ("ci high", max(res["timeout_points_ci"][1] + V, 1e-3))):
        pp = vl.p_challenge(s, D, vl.optimal_logb(G, L, odds0))
        miss = 1 - float(pp[s > 0].sum()) / int((s > 0).sum())
        res[f"optimal_miss_share_{lab}"] = {"L": L, "miss_share": miss}
        print(f"  optimal miss share at L {L:.3f} ({lab}): {miss:.3f}; observed {res['observed_miss_share']:.3f}")
    # the budget: a challenge spent now is not available later in the game; a
    # failure costs the timeout, T, and from 2023-24 a successful second challenge costs it too
    bi = _budget_inputs(tr, out, gv)
    g = bi["g"]
    Tci = [max(x, 0.0) for x in res["timeout_points_ci"]]
    bud: dict = {"team_games": int((g.start >= 0).sum()), "window_calls": bi["w"].height, "T_estimate": max(T, 0.0), "T_ci": Tci}
    for lab, Tv in (("estimate", max(T, 0.0)), ("ci low", Tci[0]), ("ci high", Tci[1]), ("T + option value (the static cost)", max(L_ext, 0.0))):
        bud[f"optimal_miss_share {lab}"] = {"T": Tv, "miss_share": bd.optimal_miss_share(g, Tv)}
    bud["T_matching_observed"] = bd.T_matching(g, res["observed_miss_share"])
    # one population for both policies: the incorrect calls of team-games that start the window with a challenge, a call
    # met after the challenges are spent counted as uncorrected
    w = bi["w"]
    made = bd.grid(g, w["challenged"].cast(pl.Float64).to_numpy())
    _, H_, F_ = bd.backward(g, max(T, 0.0))
    P_, C_ = bd.forward(g, H_, F_)
    bud["common population"] = {"incorrect": int((g.valid & g.sig & (g.start[:, None] >= 0)).sum()), "observed": bd.uncorrected_share(g, made),
                                "optimal": bd.uncorrected_share(g, C_), "challenges observed": float(made[g.valid].sum()), "challenges optimal": float(C_[g.valid].sum()),
                                "optimal reach": float(P_.sum(axis=2)[g.valid & g.sig].sum())}
    # the 4th quarter alone: no challenge of an overtime's first minutes can fall between two window calls
    reg = replace(g, valid=g.valid & (bd.grid(g, w["period"].cast(pl.Float64).to_numpy()) == 4))
    rt = t.filter(pl.col("signal") & (pl.col("period") == 4))
    bud["fourth quarter"] = {"observed": 1 - float(rt["challenged"].mean()), "optimal": bd.optimal_miss_share(reg, max(T, 0.0)), "incorrect": rt.height}
    print(f"  common population: {bud['common population']}")
    print(f"  fourth quarter only: {bud['fourth quarter']}")
    res["budget"] = bud
    print(f"  with the budget ({bud['team_games']} team-games, {bud['window_calls']} window calls): optimal miss share at T {bud['T_estimate']:.3f} "
          f"{bud['optimal_miss_share estimate']['miss_share']:.3f}, at the interval's ends {Tci[0]:.3f} / {Tci[1]:.3f}: "
          f"{bud['optimal_miss_share ci low']['miss_share']:.3f} / {bud['optimal_miss_share ci high']['miss_share']:.3f}, at T + option value {L_ext:.3f}: "
          f"{bud['optimal_miss_share T + option value (the static cost)']['miss_share']:.3f}; the observed share {res['observed_miss_share']:.3f} is optimal at T {bud['T_matching_observed']:.3f}")
    return res


def check37(tr: pl.DataFrame) -> dict:
    """Check 37: timeouts held as a shifter of skill as well as the threshold.
    False alarms are flat in timeouts held and only hits differ, so the threshold reading of check 33 needs the shift of
    d' beside it. Margin and minutes left shift c, as in check 33."""
    print("\n===== Check 37: timeouts held shifting d' and c (margin and minutes left on c)")
    t = lead(tr).with_columns(pl.col("margin").clip(-10, 10).alias("mg"), (pl.col("clock_sec") / 60).alias("minutes_left"))
    m = sdt.model(t, d_cols=["to_left"], c_cols=["mg", "minutes_left", "to_left"])
    th, nll0 = m.fit()
    se = sdt.shift_se(m, th)
    res: dict = {"trials": t.height, "loglik": -nll0}
    for k in ("d:to_left", "c:to_left"):
        i = m.names.index(k)
        lr = max(2 * (sdt.restricted_nll(m, th, {i: 0.0}) - nll0), 0.0)
        res[k] = {"est": float(th[i]), "se": se[k], "lr": lr, "p": float(sdt.chi2.sf(lr, 1))}
        print(f"  {k}: {th[i]:+.3f} ({se[k]:.3f}), LR {lr:.2f}, p {res[k]['p']:.4f}")
    rates = t.group_by("to_left", "signal").agg(pl.len().alias("n"), pl.col("challenged").mean().alias("rate")).sort("signal", "to_left")
    res["rates"] = rates.rows()
    print(f"  rates (timeouts left, incorrect call, n, rate): {[(a, b, n, round(r, 3)) for a, b, n, r in rates.rows()]}")
    return res


def balance(t: pl.DataFrame) -> pl.DataFrame:
    """Opportunities after a failed and after a successful previous challenge: share of incorrect calls, mean absolute
    margin, seconds left, share of out-of-bounds calls and share with two timeouts held."""
    return (t.with_columns(pl.when(pl.col("prev_fail") == 1).then(pl.lit("fail")).otherwise(pl.lit("success")).alias("prev"))
            .group_by("prev").agg(pl.len().alias("n"), pl.col("signal").cast(pl.Float64).mean().alias("incorrect"),
                                  pl.col("margin").abs().cast(pl.Float64).mean().alias("abs_margin"), pl.col("clock_sec").mean().alias("seconds_left"),
                                  (pl.col("kind") == "oob").cast(pl.Float64).mean().alias("oob"), (pl.col("to_left") == 2).cast(pl.Float64).mean().alias("two_timeouts"))
            .sort("prev"))


def check39(tr: pl.DataFrame) -> dict:
    """Check 39: balance of the opportunities by previous outcome, and the
    model of Table 4 with season effects on d' as well as c."""
    print("\n===== Check 39: balance by previous outcome; season effects on d' as well as c")
    el = rj.prepare(lead(tr))
    res: dict = {}
    for lab, x in (("all seasons", el), ("before 2023-24", el.filter(pl.col("season") < "2023-24")), ("from 2023-24", el.filter(pl.col("season") >= "2023-24"))):
        b = balance(x)
        res[f"balance {lab}"] = b.to_dicts()
        print(f"  balance, {lab}: {[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in b.to_dicts()]}")
    t = lead(tr)
    base = fit_model(sdt.model(t))
    r = fit_model(sdt.model(t, d_dummies=["season"]))
    r["lr_vs_main"] = 2 * (base["nll"] - r["nll"])
    show("season effects on d' as well as c", r)
    print(f"    LR against the main model {r['lr_vs_main']:.2f} on {len(r['th']) - len(base['th'])} df")
    res["season on d"] = r
    return res


def miss_share_boot(t: pl.DataFrame, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Miss shares (unchallenged share of incorrect calls) over bootstrap resamples of coaches."""
    g = t.filter(pl.col("signal")).group_by("coach_id").agg(pl.len().alias("n"), (~pl.col("challenged")).sum().alias("m")).sort("coach_id")
    n, mm = g["n"].to_numpy().astype(float), g["m"].to_numpy().astype(float)
    idx = rng.integers(0, len(n), size=(reps, len(n)))
    return mm[idx].sum(axis=1) / n[idx].sum(axis=1)


def failure_cost(b: np.ndarray, win_slope: float, option: float, free_disposal: bool) -> np.ndarray:
    """Cost of a failed challenge in points: the timeout's value (win probability b over wins per point) plus the
    option value of the challenge. With free disposal a timeout is worth at least zero; without it the cost is floored
    at 0.001 points."""
    if free_disposal:
        return np.maximum(b / win_slope, 0.0) + option
    return np.maximum(b / win_slope + option, 1e-3)


def coach_season_impulses(t: pl.DataFrame, lam: float) -> pl.DataFrame:
    """Per coach-season: the forgone value of the misses (sum of `forgone` over unchallenged incorrect calls), the false
    alarms and their loss (sum of `loss` over challenged correct calls), the impulse imbalance (miss value minus lam x
    the false alarms' loss; positive pushes toward challenging more) and the share of opportunities that were incorrect
    calls (set by the officials, not by the coach). forgone and loss are per call, with the budget (budget.call_stakes)."""
    return (t.group_by("coach_id", "season")
            .agg((pl.col("forgone") * (pl.col("signal") & ~pl.col("challenged"))).sum().alias("miss_value"),
                 (~pl.col("signal") & pl.col("challenged")).sum().alias("false_alarms"),
                 (pl.col("loss") * (~pl.col("signal") & pl.col("challenged"))).sum().alias("fa_loss"),
                 pl.col("signal").mean().alias("inc_share"), pl.len().alias("n"))
            .with_columns((pl.col("miss_value") - lam * pl.col("fa_loss")).alias("imbalance")))


def with_previous_season(t: pl.DataFrame, cs: pl.DataFrame, seasons: list[str]) -> pl.DataFrame:
    """Trials of a coach's season joined to the same coach's values in the season just before (inner join)."""
    nxt = {a: b for a, b in zip(seasons, seasons[1:])}
    prev = (cs.with_columns(pl.col("season").replace_strict(nxt, default=None).alias("season")).filter(pl.col("season").is_not_null())
            .select("coach_id", "season", *[pl.col(c).alias(f"{c}_prev") for c in ("imbalance", "inc_share", "miss_value", "false_alarms")]))
    return t.join(prev, on=["coach_id", "season"], how="inner")


def check40(tr: pl.DataFrame, out: Path, reps: int = 2000) -> dict:
    """Check 40: learning direction theory's impulse balance (Selten, Abbink and Cox 2005). (a) League level: the
    common shift of the thresholds-as-choices thresholds at which the impulse toward challenging (forgone value of
    misses) balances the impulse away from it (loss on failed challenges, weighted lam; with 'timeout only' the later use of the challenge counts once), both valued with the budget
    under the shifted policy (budget.impulses), and the miss share there, against the observed one; at the timeout's
    estimated value (draws as in check 38, at least zero) and at the value at which the observed share is optimal; the
    value and the perceived share of misses that would balance at the fitted thresholds. (b) Within coach: next
    season's threshold on this season's impulse imbalance, each call's stakes valued with the budget in the state the
    coach held, and on this season's share of incorrect calls among the opportunities (set by the officials), each with
    the coach's mean (Mundlak) beside it."""
    print(f"\n===== Check 40: impulse balance (learning direction theory), league level and within coach, with the budget")
    gv = json.loads((out / "claim2.json").read_text())["14 cost"]["values"]
    c22 = json.loads((out / "check22.json").read_text())
    bi = _budget_inputs(tr, out, gv)
    g, B, sd_b, t, w = bi["g"], bi["B"], bi["sd_b"], bi["t"], bi["w"]
    obs = 1 - float(t.filter(pl.col("signal"))["challenged"].mean())
    Hf, Ff = bd.threshold_policy(g, B, sd_b)
    _, H, F = bd.backward(g, 0.0, (Hf, Ff))
    fitted = bd.miss_share(g, *bd.forward(g, H, F))
    T_ext = max(float(c22["timeout_points"]), 0.0)
    T_imp = float(c22["budget"]["T_matching_observed"])
    res: dict = {"observed_miss_share": obs, "fitted_miss_share": fitted, "L_external": T_ext, "L_implied": T_imp}
    print(f"  observed miss share {obs:.3f}; model at the fitted thresholds {fitted:.3f}; timeout value: estimate {T_ext:.3f}, at which the observed share is optimal {T_imp:.3f} points")
    rng = np.random.default_rng(SEED)
    b = rng.normal(c22["timeout_win_prob"], c22["timeout_win_se"], size=reps)
    Ts = np.maximum(b / gv["win_slope"], 0.0)
    nodes = np.linspace(0.0, float(Ts.max()), 61)  # the balance is smooth in the timeout's value: interpolated over the draws
    q = lambda x: [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.5)), float(np.quantile(x, 0.975))]  # noqa: E731
    for key, lam, ol in (("lam 2", 2.0, True), ("lam 2, timeout only", 2.0, False), ("lam 1", 1.0, True)):
        r: dict = {}
        for lab, Tv in (("external", T_ext), ("implied", T_imp)):
            ib = bd.impulse_balance(g, Tv, B, sd_b, lam, option_loss=ol)
            r[lab] = {**ib, "L": Tv, "perceived_share_to_balance": bd.balancing_perception(g, Tv, B, sd_b, lam, ol)}
        draws = np.interp(Ts, nodes, [bd.impulse_balance(g, float(Tv), B, sd_b, lam, option_loss=ol)["miss_share"] for Tv in nodes])
        r["external draws"] = {"miss_share": q(draws), "share_below_observed": float((draws < obs).mean())}
        r["L_to_balance_at_fitted"] = brentq(lambda Tv: bd.balancing_perception(g, Tv, B, sd_b, lam, ol) - 1.0, 0.0, 50.0)
        res[key] = r
        print(f"  loss weight {key[4:]}: balance miss share at the estimated timeout value {r['external']['miss_share']:.3f} "
              f"(draws {r['external draws']['miss_share']}, below observed in {r['external draws']['share_below_observed']:.3f}), "
              f"at the value that makes the observed share optimal {r['implied']['miss_share']:.3f}; the timeout value that balances at the fitted thresholds {r['L_to_balance_at_fitted']:.3f} points; "
              f"perceived share of misses that balances at the estimate {r['external']['perceived_share_to_balance']:.3f}, at the matching value {r['implied']['perceived_share_to_balance']:.3f}", flush=True)
    # (b) within coach
    seasons = list(d.MAIN_SEASONS)
    for lab, Tv in (("external", T_ext), ("implied", T_imp)):
        fg, ls = bd.call_stakes(g, Tv, B, sd_b, bi["state"])
        fr, lr_ = np.zeros(w.height), np.zeros(w.height)
        fr[g.row[g.valid]], lr_[g.row[g.valid]] = fg[g.valid], ls[g.valid]
        tg = w.with_columns(pl.Series("forgone", fr), pl.Series("loss", lr_)).filter(pl.col("ch_left"))
        cs = coach_season_impulses(tg, 2.0)
        x = with_previous_season(tg, cs, seasons)
        cs_prev = x.select("coach_id", "season", "imbalance_prev", "inc_share_prev").unique()
        stats_ = cs_prev.select(pl.col("imbalance_prev").mean().alias("mi"), pl.col("imbalance_prev").std().alias("si"),
                                pl.col("inc_share_prev").mean().alias("ms"), pl.col("inc_share_prev").std().alias("ss")).to_dicts()[0]
        x = x.with_columns(((pl.col("imbalance_prev") - stats_["mi"]) / stats_["si"]).alias("imb"),
                           ((pl.col("inc_share_prev") - stats_["ms"]) / stats_["ss"]).alias("incs"))
        cm = x.select("coach_id", "season", "imb", "incs").unique().group_by("coach_id").agg(pl.col("imb").mean().alias("imb_mean"), pl.col("incs").mean().alias("incs_mean"))
        x = x.join(cm, on="coach_id")
        rb: dict = {"trials": x.height, "coach_seasons": cs_prev.height, "coaches": x["coach_id"].n_unique()}
        for name, cols in (("imbalance", ["imb", "imb_mean"]), ("incorrect share", ["incs", "incs_mean"])):
            if lab == "implied" and name == "incorrect share":
                continue
            m = sdt.model(x, c_cols=cols)
            th, nll0 = m.fit()
            se = sdt.shift_se(m, th)
            k = f"c:{cols[0]}"
            i = m.names.index(k)
            lr = max(2 * (sdt.restricted_nll(m, th, {i: 0.0}) - nll0), 0.0)
            rb[name] = {"est": float(th[i]), "se": se[k], "lr": lr, "p": float(sdt.chi2.sf(lr, 1))}
            print(f"  within coach, timeout value {lab}, next season's threshold on this season's {name} (per SD, coach mean beside): "
                  f"{th[i]:+.3f} ({se[k]:.3f}), LR {lr:.2f}, p {rb[name]['p']:.3f}; {rb['trials']} trials, {rb['coach_seasons']} coach-seasons, {rb['coaches']} coaches", flush=True)
        res[f"within coach, cost {lab}"] = rb
    return res


def check38(tr: pl.DataFrame, out: Path, reps: int = 2000) -> dict:
    """Check 38: the observed minus the optimal miss share of check 22, with
    its uncertainty. Each draw takes the observed share from a resample of coaches, the timeout's value from the normal
    approximation of the external estimate (at least zero), and the skill parameters of the thresholds-as-choices fit
    (mu_d and the shifts of d') from their observed-information covariance. The lead row is the optimum with the
    challenge budget (budget.py); the static benchmark (timeout plus the option value at
    the observed policy, each opportunity on its own) is kept beside it for comparison."""
    print(f"\n===== Check 38: observed minus optimal miss share ({reps} draws)")
    t = lead(tr)
    gv = json.loads((out / "claim2.json").read_text())["14 cost"]["values"]
    c22 = json.loads((out / "check22.json").read_text())
    a = _choice_inputs(t, out, gv, False)
    s, G, odds0 = a["s"], a["G"], a["odds0"]
    v = json.loads((out / "variants.json").read_text())[KEY4]
    m = sdt.model(t, threshold="choice")
    th = np.array(v["th"])
    free, cov = sdt.shift_cov(m, th)
    d_pos = [0] + [i for i in range(5, len(th)) if m.names[i].startswith("d:")]
    sub = [free.index(i) for i in d_pos]
    rng = np.random.default_rng(SEED)
    dd = rng.multivariate_normal(th[d_pos], cov[np.ix_(sub, sub)], size=reps)
    b = rng.normal(c22["timeout_win_prob"], c22["timeout_win_se"], size=reps)
    pos = s > 0
    Ds = [dd[r, 0] + m.xd @ dd[r, 1:] for r in range(reps)]
    obs = miss_share_boot(t, reps, rng)
    q = lambda x: [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.5)), float(np.quantile(x, 0.975))]  # noqa: E731
    res: dict = {"reps": reps, "observed": q(obs), "share_timeout_value_negative": float((b < 0).mean())}
    print(f"  observed miss share (2.5%, 50%, 97.5%): {res['observed']}; draws with the timeout's value below zero {res['share_timeout_value_negative']:.3f}")
    bi = _budget_inputs(tr, out, gv)
    g, mw = bi["g"], bi["m"]
    Tb = np.maximum(b / gv["win_slope"], 0.0)
    for lab, fd in (("free disposal (a timeout is worth at least zero)", True), ("static benchmark without the budget, free disposal", False)):
        L = Tb if fd else failure_cost(b, gv["win_slope"], c22["option_value_mean"], True)
        opt = np.empty(reps)
        for r in range(reps):
            if fd:  # with the budget: T only, the challenge's later use valued in the sequence
                Dw = dd[r, 0] + mw.xd @ dd[r, 1:]
                opt[r] = bd.optimal_miss_share(replace(g, D=bd.grid(g, Dw, 1.0)), float(L[r]))
            else:
                pp = vl.p_challenge(s, Ds[r], vl.optimal_logb(G, L[r], odds0))
                opt[r] = 1 - float(pp[pos].sum()) / int(pos.sum())
        gap = obs - opt
        res[lab] = {"optimal": q(opt), "gap": q(gap), "share_gap_positive": float((gap > 0).mean()), "cost": q(L)}
        print(f"  {lab}: cost {res[lab]['cost']}; optimal miss share {res[lab]['optimal']}; gap {res[lab]['gap']}; "
              f"share of draws with observed above optimal {res[lab]['share_gap_positive']:.3f}")
    return res


def checks23_25(tr: pl.DataFrame, ch: pl.DataFrame, tg: pl.DataFrame, out: Path) -> dict:
    print("\n===== Checks 23-25: what the success rate measures (seasons 2019-20 to 2025-26; split halves of each coach's games)")
    rng = np.random.default_rng(SEED)
    splits, perms = 200, 500
    c = acc.challenge_sample(ch, tg, d.MAIN_SEASONS).with_columns((pl.col("y") - pl.col("p")).alias("res")).select("coach_id", "game_id", "season", "y", "res")
    f = acc.frequency_sample(ch, tg, d.MAIN_SEASONS).with_columns((pl.col("y") - pl.col("p")).alias("res")).select("coach_id", "game_id", "res")
    t = lead(tr).with_columns(pl.col("challenged").cast(pl.Float64).alias("chd"))
    t = t.with_columns((pl.col("chd") - pl.col("chd").mean().over("season", "kind", "signal")).alias("res"))
    catch = t.filter(pl.col("signal")).select("coach_id", "game_id", "res")
    fa = t.filter(~pl.col("signal")).select("coach_id", "game_id", "res")
    gv = json.loads((out / "claim2.json").read_text())["14 cost"]["values"]
    a = _choice_inputs(t, out, gv, False)
    L_imp = vl.implied_cost(a["G"], a["B0"], a["odds0"])
    val = np.where(t["challenged"].to_numpy() & t["signal"].to_numpy(), a["G"], np.where(t["challenged"].to_numpy(), -L_imp, 0.0))
    net = t.select("coach_id", "game_id").with_columns(pl.Series("v", val))
    res: dict = {"splits": splits, "perms": perms}

    def sc(lab: str, x: pl.DataFrame, xc: str, y: pl.DataFrame, yc: str, mx: int, my: int, rank: bool = False) -> None:
        r = ms.split_corr(x, xc, y, yc, splits, perms, rng, mx, my, rank)
        res[lab] = r
        print(f"  {lab}: r {r['r']:+.3f} (p {r['p']:.3f}; 95% of the null within +-{r['null_95']:.3f}; coaches {r['coaches']:.0f})", flush=True)

    print(" split-half reliability across coaches (the same measure in both halves):")
    sc("reliability success", c, "res", c, "res", 3, 3)
    big = c.group_by("coach_id").agg(pl.len().alias("n")).filter(pl.col("n") >= 50)["coach_id"].implode()
    c50 = c.filter(pl.col("coach_id").is_in(big))
    sc("reliability success, coaches with 50 or more challenges", c50, "res", c50, "res", 3, 3)
    sc("reliability frequency", f, "res", f, "res", 10, 10)
    sc("reliability catch rate", catch, "res", catch, "res", 2, 2)
    sc("reliability false-alarm rate", fa, "res", fa, "res", 10, 10)
    print(" 23, success rate in one half against the other measures in the other half:")
    sc("23 success vs catch rate", c, "res", catch, "res", 3, 2)
    sc("23 success vs false-alarm rate", c, "res", fa, "res", 3, 10)
    sc("23 success vs frequency", c, "res", f, "res", 3, 10)
    sc("23 catch rate vs frequency", catch, "res", f, "res", 2, 10)
    eb = pl.read_csv(out / "coach_sdt_eb.csv")
    cm = c.group_by("coach_id").agg(pl.col("res").mean().alias("success"), pl.len().alias("n")).join(eb, on="coach_id")
    res["23 success vs EB threshold (full sample)"] = float(np.corrcoef(cm["success"].to_numpy(), cm["c_eb"].to_numpy())[0, 1])
    print(f"  23 success vs the empirical-Bayes threshold, full sample (shares noise): {res['23 success vs EB threshold (full sample)']:+.3f}, coaches {cm.height}")
    print(" 25, ranks: success rate in one half against the net value of the window decisions in the other:")
    sc("25 success vs net value (rank)", c, "res", net, "v", 3, 5, rank=True)
    sc("25 catch rate vs net value (rank)", catch, "res", net, "v", 2, 5, rank=True)

    # 24: the season-to-season correlation of success that thresholds or skill would produce
    print(" 24, the season-to-season correlation of success implied by the window model:")
    th = np.array(json.loads((out / "claim1.json").read_text())["lead"]["th"])
    m = sdt.model(t)
    mu_d, mu_c, sd_d, sd_c, _, delta, beta = m.unpack(th)
    Dbar, Cbar, pi1 = float(np.mean(mu_d + m.xd @ delta)), float(np.mean(mu_c + m.xc @ beta)), float(t["signal"].mean())
    pairs = (c.group_by("coach_id", "season").agg(pl.len().alias("n")).sort("coach_id", "season")
             .with_columns(pl.col("n").shift(1).over("coach_id").alias("n_prev"), pl.col("season").shift(1).over("coach_id").alias("s_prev"))
             .filter(pl.col("n_prev").is_not_null() & (pl.col("season").str.slice(0, 4).cast(pl.Int64) - pl.col("s_prev").str.slice(0, 4).cast(pl.Int64) == 1)))
    n_prev, n_now = pairs["n_prev"].to_numpy(), pairs["n"].to_numpy()
    pbar = float(c["y"].mean())
    obs = json.loads((out / "accuracy.json").read_text())
    res["24 inputs"] = {"D": Dbar, "C": Cbar, "pi1": pi1, "window_success": float(ms.success_rate(Dbar, Cbar, pi1)), "all_success": pbar,
                        "pairs": len(n_prev), "median_n": float(np.median(n_now))}
    print(f"  window model at the mean cell: D {Dbar:.3f}, C {Cbar:.3f}, pi1 {pi1:.3f}, success {res['24 inputs']['window_success']:.3f} "
          f"(all challenges {pbar:.3f}); {len(n_prev)} consecutive coach-season pairs, median {np.median(n_now):.0f} challenges")
    for lab, tau in (("none", 0.0), ("thresholds (sd of c %.3f)" % sd_c, ms.success_sd(Dbar, Cbar, pi1, sd_c, "threshold")),
                     ("skill sd 0.25", ms.success_sd(Dbar, Cbar, pi1, 0.25, "skill")), ("skill sd 0.30", ms.success_sd(Dbar, Cbar, pi1, 0.30, "skill")),
                     ("thresholds and skill sd 0.30", float(np.hypot(ms.success_sd(Dbar, Cbar, pi1, sd_c, "threshold"), ms.success_sd(Dbar, Cbar, pi1, 0.30, "skill"))))):
        sims = ms.sim_season_corr(n_prev, n_now, pbar, tau, 2000, rng)
        res[f"24 {lab}"] = {"sd_success": tau, "mean": float(np.mean(sims)), "lo": float(np.quantile(sims, 0.025)), "hi": float(np.quantile(sims, 0.975))}
        print(f"  {lab}: SD of success across coaches {tau:.4f}; implied season-to-season correlation {np.mean(sims):+.3f} "
              f"(95% of simulations {np.quantile(sims, 0.025):+.3f} to {np.quantile(sims, 0.975):+.3f})", flush=True)
    print("  observed (accuracy.json):", {k: v for k, v in obs.items() if "corr" in k.lower() or "season" in k.lower()})
    return res


OMICRON = ("2021-12-15", "2022-01-15")  # the 2021-22 wave of health-and-safety-protocol absences


def check26(inp: d.Inputs, tr: pl.DataFrame, tg: pl.DataFrame) -> dict:
    print("\n===== Check 26: stand-in head coaches (lead sample)")
    ej = pl.concat([d.pbp(inp, s).filter(pl.col("action_type") == "Ejection").select("game_id", "period", "sec", "person_id").collect()
                    for s in d.MAIN_SEASONS]).with_columns(pl.col("person_id").cast(pl.Int64, strict=False)).drop_nulls("person_id")
    t = lead(tr).join(tg.select("game_id", "team", "date"), on=["game_id", "team"], how="left")
    t = t.with_columns(op.after_ejection(t, ej))
    lo, hi = (pl.lit(x).str.to_date() for x in OMICRON)
    t = t.with_columns(((pl.col("date") >= lo) & (pl.col("date") <= hi)).fill_null(False).alias("omicron"))
    res: dict = {"ejections": ej.height, "after_ejection": counts(t.filter(pl.col("after_ejection"))), "omicron": counts(t.filter(pl.col("omicron")))}
    print(f"  ejections in the play-by-play {ej.height}; lead trials after the team's head coach was ejected: {res['after_ejection']['trials']} "
          f"(challenged {res['after_ejection']['hit'] + res['after_ejection']['fa']}); in {OMICRON[0]} to {OMICRON[1]}: {res['omicron']['trials']} "
          f"(challenged {res['omicron']['hit'] + res['omicron']['fa']})")
    for lab, keep in (("without trials after an ejection", ~pl.col("after_ejection")), ("without the Omicron weeks", ~pl.col("omicron")),
                      ("without both", ~pl.col("after_ejection") & ~pl.col("omicron"))):
        r = fit_model(sdt.model(t.filter(keep)))
        res[lab] = r
        show(f"claim 1 {lab}", r)
        lp = rj.lpm(rj.prepare(t.filter(keep)), ["prev_fail"])
        res[f"claim 2 {lab}"] = lp
        print("    claim 2 " + fmt(lp, "prev_fail"))
    return res


def check27(tr: pl.DataFrame, pn: pl.DataFrame, reps: int = 999) -> dict:
    """Check 27: does the shift after a failure shrink with the
    coach's challenge experience? Experience: challenges in all earlier games since 2019-20 (exp_n) and in earlier games
    of the season (exp_s). Claim 2's linear probability model before 2023-24 with prev_fail x log(1 + experience) and
    prev_fail by experience tercile; on all seasons with prev_fail x era, without and with the experience interaction;
    failure minus success in H, F, d' and c by tercile (coach bootstrap); challenges per coach-game by era."""
    print("\n===== Check 27: the shift after a failure by the coach's challenge experience")
    rng = np.random.default_rng(SEED)
    res: dict = {}
    f = pn.filter(pl.col("season").is_in(d.MAIN_SEASONS)).with_columns((pl.col("season") >= rj.ERA2).alias("era2"))
    per = (f.group_by("era2").agg(pl.len().alias("coach_games"), pl.col("n").sum().alias("challenges"), pl.col("n").mean().alias("per_coach_game"),
                                  (pl.col("n") > 0).mean().alias("any")).sort("era2"))
    per_s = f.group_by("season").agg(pl.col("n").mean().alias("per_coach_game"), (pl.col("n") > 0).mean().alias("any")).sort("season")
    res["challenges per coach-game"] = {"era": per.to_dicts(), "season": per_s.to_dicts()}
    print("  challenges per coach-game (era2 = from 2023-24):")
    print(per)
    print(per_s)
    el = (rj.prepare(lead(tr)).join(rj.season_experience(pn), on=["coach_id", "game_id"], how="left")
          .with_columns((pl.col("season") >= rj.ERA2).cast(pl.Int64).alias("era2"))
          .with_columns((pl.col("prev_fail") * pl.col("era2")).alias("pf_era2"), (pl.col("signal").cast(pl.Int64) * pl.col("era2")).alias("wrong_era2")))
    print(f"  main sample {el.height}; without career experience {el['exp_n'].null_count()}, without season experience {el['exp_s'].null_count()}")
    print("  experience by era (median, mean):", el.group_by("era2").agg(pl.col("exp_n").median().alias("exp_n_med"), pl.col("exp_n").mean().alias("exp_n_mean"),
                                                                           pl.col("exp_s").median().alias("exp_s_med"), pl.col("exp_s").mean().alias("exp_s_mean")).sort("era2").rows())
    for col, lab in (("exp_n", "career (all earlier games since 2019-20)"), ("exp_s", "season so far")):
        print(f"\n  --- experience: {lab}")
        r: dict = {}
        pre, cuts = rj.experience_terms(el.filter((pl.col("season") < rj.ERA2) & pl.col(col).is_not_null()), col)
        r["pre cuts"] = cuts
        r["pre base"] = rj.lpm(pre, ["prev_fail"])
        r["pre log"] = rj.lpm(pre, ["prev_fail", "pf_lx", "lx"])
        r["pre tercile"] = rj.lpm(pre, ["pf_t1", "pf_t2", "pf_t3", "t2", "t3"])
        print(f"  before 2023-24, tercile cuts {cuts[0]:.1f} and {cuts[1]:.1f}")
        print("    same sample, no interaction: " + fmt(r["pre base"], "prev_fail"))
        print("    log interaction: " + fmt(r["pre log"], "prev_fail") + "\n      " + fmt(r["pre log"], "pf_lx"))
        for v in ("pf_t1", "pf_t2", "pf_t3"):
            print("    tercile " + fmt(r["pre tercile"], v))
        al, cuts_a = rj.experience_terms(el.filter(pl.col(col).is_not_null()), col)
        r["all cuts"] = cuts_a
        r["all era"] = rj.lpm(al, ["prev_fail", "pf_era2"], extra=["wrong_era2"])
        r["all era log"] = rj.lpm(al, ["prev_fail", "pf_era2", "pf_lx", "lx"], extra=["wrong_era2"])
        r["all tercile"] = rj.lpm(al, ["pf_t1", "pf_t2", "pf_t3", "t2", "t3"])
        print(f"  all seasons, tercile cuts {cuts_a[0]:.1f} and {cuts_a[1]:.1f}; share from 2023-24 by tercile:",
              al.group_by("tercile").agg(pl.col("era2").mean().round(3), pl.len()).sort("tercile").rows())
        print("    era only: " + fmt(r["all era"], "prev_fail") + "\n      " + fmt(r["all era"], "pf_era2"))
        print("    era and log experience: " + fmt(r["all era log"], "prev_fail") + "\n      " + fmt(r["all era log"], "pf_era2") + "\n      " + fmt(r["all era log"], "pf_lx"))
        for v in ("pf_t1", "pf_t2", "pf_t3"):
            print("    tercile " + fmt(r["all tercile"], v))
        for samp, x in (("pre", pre), ("all", al)):
            for k in (1, 2, 3):
                b = rj.by_previous(x.filter(pl.col("tercile") == k), reps, rng)
                r[f"sdt {samp} tercile {k}"] = b
                print(f"    signal detection, {samp}, tercile {k}: failure minus success (coach bootstrap) {b['diff']}", flush=True)
        res[col] = r
    return res

def _era_set(x: pl.DataFrame, fe: list[str] | None = None, num: list[str] | None = None) -> dict:
    """Claim 2's model before 2023-24, from 2023-24, and on all seasons with prev_fail x era (wrong x era as a control)."""
    x = x.with_columns((pl.col("season") >= rj.ERA2).cast(pl.Int64).alias("era2")).with_columns(
        (pl.col("prev_fail") * pl.col("era2")).alias("pf_era2"), (pl.col("signal").cast(pl.Int64) * pl.col("era2")).alias("wrong_era2"))
    return {"pre": rj.lpm(x.filter(pl.col("era2") == 0), ["prev_fail"], fe=fe, num=num),
            "post": rj.lpm(x.filter(pl.col("era2") == 1), ["prev_fail"], fe=fe, num=num),
            "all": rj.lpm(x, ["prev_fail", "pf_era2"], fe=fe, num=num, extra=["wrong_era2"])}


def check28(tr: pl.DataFrame) -> dict:
    """Check 28: the smaller shift from 2023-24 under (1) the most recent feedback: without trials
    after a challenge earlier in the game, and with the previous outcome redefined to include it; (2) coaches seen in
    both eras; (3) coach x era and coach x team effects; (4) games since the previous challenge."""
    print("\n===== Check 28: the shift after a failure before and from 2023-24")
    base = lead(tr)
    el = rj.prepare(base)
    era2 = pl.col("season") >= rj.ERA2
    pre_c = set(el.filter(~era2)["coach_id"].to_list())
    both = sorted(pre_c & set(el.filter(era2)["coach_id"].to_list()))
    fe_ce, fe_ct = ["season", "kind", "coach_era"], ["season", "kind", "coach_team"]
    elx = el.with_columns(pl.concat_str(pl.col("coach_id").cast(pl.String), era2.cast(pl.String), separator="|").alias("coach_era"),
                          pl.concat_str(pl.col("coach_id").cast(pl.String), pl.col("team"), separator="|").alias("coach_team"),
                          pl.col("gap").is_between(2, 3).cast(pl.Int64).alias("g23"), (pl.col("gap") >= 4).cast(pl.Int64).alias("g4"))
    print(f"  main sample {el.height}; from 2023-24 after a challenge earlier in the game {el.filter(era2 & (pl.col('n_prior') > 0)).height}; "
          f"coaches in both eras {len(both)}; coach-team spells {elx['coach_team'].n_unique()} for {elx['coach_id'].n_unique()} coaches")
    variants = {
        "main": _era_set(el),
        "1a without trials after a challenge earlier in the game": _era_set(el.filter(~(era2 & (pl.col("n_prior") > 0)))),
        "1b previous outcome = most recent challenge, the game included": _era_set(rj.prepare(rj.recent_previous(base))),
        "2 coaches seen in both eras": _era_set(el.filter(pl.col("coach_id").is_in(both))),
        "3a coach x era effects": _era_set(elx, fe=fe_ce),
        "3b coach x team effects": _era_set(elx, fe=fe_ct),
        "4 games since the previous challenge (2-3, 4+)": _era_set(elx, num=["ot", "g23", "g4"]),
    }
    for lab, r in variants.items():
        print(f"  {lab}")
        print("    before 2023-24: " + fmt(r["pre"], "prev_fail"))
        print("    from 2023-24:   " + fmt(r["post"], "prev_fail"))
        print("    all, difference from 2023-24: " + fmt(r["all"], "pf_era2"), flush=True)
    return variants

def checks29_31(tr: pl.DataFrame, pn: pl.DataFrame, reps: int = 999) -> dict:
    """Checks 29-31. 29: the failure-success contrast split into failure and success against a
    reference without a recent challenge (full-game lags; trials without a previous challenge this season). 30: whether
    the shift after a failure fades with the games since that challenge, when no other challenge came in between
    (trials and full-game panel). 31: the direction test of Selten, Abbink and Cox (2005), adapted."""
    print("\n===== Checks 29-31: failure and success against a reference, persistence, the direction test")
    rng = np.random.default_rng(SEED)
    pre = [s for s in d.MAIN_SEASONS if s < rj.ERA2]
    res: dict = {}
    # 29
    for lab, seasons in (("all seasons", d.MAIN_SEASONS), ("before 2023-24", pre)):
        lg = rj.lags(rj.full_game(pn, seasons))
        res[f"29 full-game lags, {lab}"] = lg
        for x in lg:
            print(f"  29 full-game {lab}, lag {x['lag']}: failure {x['fail'][0]:+.3f} ({x['fail'][1]:.3f}), success {x['succ'][0]:+.3f} ({x['succ'][1]:.3f}), "
                  f"difference {x['diff'][0]:+.3f} ({x['diff'][1]:.3f}); n {x['n']}")
    st = rj.states(lead(tr), pn)
    print(f"  29 trials: lead sample {st.height}; previous outcome {dict(st.group_by('prev').len().iter_rows())}; without game order {st['lgi'].null_count()}")
    for lab, x in (("all seasons", st), ("before 2023-24", st.filter(pl.col("season") < rj.ERA2))):
        r = rj.lpm(x, ["prev_fail", "prev_succ"], num=["ot", "lgi"])
        res[f"29 trials, {lab}"] = r
        print(f"  29 trials {lab} (reference: no previous challenge this season; log game order):\n    " + fmt(r, "prev_fail") + "\n    " + fmt(r, "prev_succ"))
        b = {"table": sdt.rate_table(x, "prev"), "fail - none": sdt.boot_diff(x, "fail", "none", reps, rng), "success - none": sdt.boot_diff(x, "success", "none", reps, rng)}
        res[f"29 rates, {lab}"] = b
        print(b["table"])
        print(f"    failure minus none {b['fail - none']}\n    success minus none {b['success - none']}", flush=True)
    # 30
    bins = [("g1", 1, 1), ("g2", 2, 2), ("g3", 3, 3), ("g46", 4, 6), ("g7", 7, 999)]
    el = rj.prepare(lead(tr))
    for lab, x in (("all seasons", el), ("before 2023-24", el.filter(pl.col("season") < rj.ERA2))):
        gb = rj.gap_bins(x, bins)
        r = rj.lpm(gb, [f"pf_{n}" for n, _, _ in bins] + [n for n, _, _ in bins[1:]])
        res[f"30 trials by gap, {lab}"] = r | {"counts": gb.group_by(pl.col("gap").clip(1, 7)).agg(pl.len(), pl.col("prev_fail").sum().alias("after_fail")).sort("gap").rows()}
        print(f"  30 trials {lab}, counts by gap (gap, trials, after a failure; 7 = 7+): {res[f'30 trials by gap, {lab}']['counts']}")
        for n, _, _ in bins:
            print("    " + fmt(r, f"pf_{n}"))
        sl = x.with_columns(pl.col("gap").cast(pl.Float64).log().alias("lgap")).with_columns((pl.col("prev_fail") * pl.col("lgap")).alias("pf_lgap"))
        r = rj.lpm(sl, ["prev_fail", "pf_lgap", "lgap"])
        res[f"30 trials slope in log gap, {lab}"] = r
        print("    slope: " + fmt(r, "prev_fail") + "\n      " + fmt(r, "pf_lgap"))
        for g, cond in (("gap 1", pl.col("gap") == 1), ("gap 2+", pl.col("gap") >= 2)):
            bd = rj.by_previous(x.filter(cond), reps, rng)
            res[f"30 rates {g}, {lab}"] = bd
            print(f"    signal detection {g}: failure minus success {bd['diff']}", flush=True)
        fg = rj.full_game(pn, d.MAIN_SEASONS if lab == "all seasons" else pre).filter(pl.col("prev_won").is_not_null())
        gb = rj.gap_bins(fg, bins)
        r = rj.next_game(gb, [f"pf_{n}" for n, _, _ in bins] + [n for n, _, _ in bins[1:]])
        res[f"30 full-game by gap, {lab}"] = r
        print(f"  30 full-game {lab}: " + ", ".join(f"pf_{n} {r[f'pf_{n}'][0]:+.3f} ({r[f'pf_{n}'][1]:.3f})" for n, _, _ in bins) + f"; n {r['n']}")
    post = [s for s in d.MAIN_SEASONS if s >= rj.ERA2]
    for lab, seasons in (("before 2023-24", pre), ("from 2023-24", post)):
        fg = rj.full_game(pn, seasons)
        r = rj.next_game(fg.filter(pl.col("prev_won").is_not_null()), ["prev_fail"])
        res[f"30 full-game baseline, {lab}"] = r
        res[f"30 full-game lags, {lab}"] = rj.lags(fg)
        print(f"  30 full-game baseline {lab}: prev_fail {r['prev_fail'][0]:+.3f} ({r['prev_fail'][1]:.3f}); n {r['n']}; lag 1 failure minus success "
              f"{res[f'30 full-game lags, {lab}'][0]['diff'][0]:+.3f} ({res[f'30 full-game lags, {lab}'][0]['diff'][1]:.3f})")
    # 31
    for lab, seasons in (("all seasons", d.MAIN_SEASONS), ("before 2023-24", pre)):
        r = rj.direction_surplus(rj.full_game(pn, seasons), 9999, rng)
        res[f"31 direction test, {lab}"] = r
        print(f"  31 direction test {lab}: coaches {r['coaches']}, games {r['games']}, mean surplus {r['mean_s']:+.3f}, median {r['median_s']:+.3f}, "
              f"share > 0 {r['share_pos']:.2f}, < 0 {r['share_neg']:.2f}, Wilcoxon p (one-sided) {r['wilcoxon_p']:.3f}, permutation p {r['perm_p']:.3f}", flush=True)
    return res


def check32(tr: pl.DataFrame, pn: pl.DataFrame, games: pl.DataFrame, reps: int = 999) -> dict:
    """Check 32: the lost-opportunity condition of learning direction theory (Selten, Abbink and
    Cox 2005, p. 9). A published miss (the L2M report grades an incorrect call against the team that the coach left
    unchallenged while holding a challenge and a timeout) indicates a lower threshold. Among coach-games whose previous
    game has an L2M report: any challenge in the game (full-game panel; coach, season and week effects) and claim 2's
    window model, on a miss in the previous game; with the previous game's challenge outcome as controls; the next
    game's miss as a placebo; the miss with a challenge held only (beside); signal detection by the previous miss."""
    print("\n===== Check 32: a published miss in the previous game (lost opportunity)")
    rng = np.random.default_rng(SEED)
    rep = set(games["game_id"].to_list())
    pre = [s for s in d.MAIN_SEASONS if s < rj.ERA2]
    post = [s for s in d.MAIN_SEASONS if s >= rj.ERA2]
    res: dict = {}
    for elig, t in (("lead", lead(tr)), ("beside", beside(tr))):
        mp = rj.miss_panel(pn, t, rep)
        for lab, seasons in (("all seasons", d.MAIN_SEASONS), ("before 2023-24", pre), ("from 2023-24", post)):
            f = rj.full_game(mp, seasons).filter(pl.col("prev_report") == 1).with_columns(pl.col("fail_1", "succ_1").fill_null(0))
            r = {"base": rj.next_game(f, ["prev_miss"]), "with previous outcome": rj.next_game(f, ["prev_miss", "fail_1", "succ_1"]),
                 "placebo": rj.next_game(f.filter(pl.col("next_report") == 1), ["prev_miss", "next_miss"]),
                 "share with a miss": float(f["prev_miss"].mean())}
            res[f"full game, {elig}, {lab}"] = r
            print(f"  full game, miss {elig}, {lab}: prev_miss {r['base']['prev_miss'][0]:+.3f} ({r['base']['prev_miss'][1]:.3f}), n {r['base']['n']}, "
                  f"mean {r['base']['mean']:.3f}, share with a miss {r['share with a miss']:.3f}; with previous outcome {r['with previous outcome']['prev_miss'][0]:+.3f} "
                  f"({r['with previous outcome']['prev_miss'][1]:.3f}); placebo next_miss {r['placebo']['next_miss'][0]:+.3f} ({r['placebo']['next_miss'][1]:.3f}) "
                  f"with prev_miss {r['placebo']['prev_miss'][0]:+.3f} ({r['placebo']['prev_miss'][1]:.3f}), n {r['placebo']['n']}", flush=True)
        if elig != "lead":
            continue
        w = (lead(tr).join(mp.select("coach_id", "game_id", "prev_report", "prev_miss", "next_report", "next_miss"), on=["coach_id", "game_id"], how="left")
             .filter(pl.col("prev_report") == 1).with_columns((pl.col("period") >= 5).cast(pl.Int64).alias("ot"),
                                                              pl.when(pl.col("prev_miss") == 1).then(pl.lit("miss")).otherwise(pl.lit("clean")).alias("pm")))
        for lab, x in (("all seasons", w), ("before 2023-24", w.filter(pl.col("season") < rj.ERA2)), ("from 2023-24", w.filter(pl.col("season") >= rj.ERA2))):
            r = rj.lpm(x, ["prev_miss"])
            res[f"window, {lab}"] = r
            print(f"  window {lab}: " + fmt(r, "prev_miss"))
            b = {"table": sdt.rate_table(x, "pm"), "diff": sdt.boot_diff(x, "miss", "clean", reps, rng, by="pm")}
            res[f"window rates, {lab}"] = b
            print(f"    miss minus clean (coach bootstrap): {b['diff']}", flush=True)
        r = rj.lpm(w.filter(pl.col("next_report") == 1), ["prev_miss", "next_miss"])
        res["window placebo, all seasons"] = r
        print("  window placebo: " + fmt(r, "next_miss") + " | " + fmt(r, "prev_miss"))
    return res


def main(argv: list[str]) -> None:
    if len(argv) < 3:
        raise SystemExit(__doc__)
    inp = d.inputs(Path(argv[0]), Path(argv[1]))
    base = inp.root / "pipeline"
    out = base / "results"
    out.mkdir(exist_ok=True)
    tr = pl.read_parquet(base / "trials.parquet")
    ch, tg, pn = pl.read_parquet(base / "challenges.parquet"), pl.read_parquet(base / "team_games.parquet"), pl.read_parquet(base / "panel.parquet")
    games = pl.read_parquet(base / "l2m_games.parquet")
    secs = argv[2:]
    if "claim1" in secs:
        save(out, "claim1", claim1(tr, out))
    th = None
    if (out / "claim1.json").exists():
        th = np.array(json.loads((out / "claim1.json").read_text())["lead"]["th"])
    if "variants" in secs:
        save(out, "variants", variants(tr))
    if "accuracy" in secs:
        save(out, "accuracy", accuracy(ch, tg, pn, tr, th))
    if "validation" in secs:
        save(out, "validation", check7(inp, tg, ch, inp.root.parent / "player_ratings.csv", pl.read_csv(out / "coach_sdt_eb.csv")))
    if "claim2" in secs:
        save(out, "claim2", claim2(tr, pn, ch, tg, games))
    if "claim3" in secs:
        save(out, "claim3", claim3(tr))
    if "appendix" in secs:
        save(out, "appendix", appendix(inp, ch, tg))
    if "check41" in secs:
        save(out, "check41", check41(inp, ch, tg))
    if "check37" in secs:
        save(out, "check37", check37(tr))
    if "check38" in secs:
        save(out, "check38", check38(tr, out))
    if "check39" in secs:
        save(out, "check39", check39(tr))
    if "check40" in secs:
        save(out, "check40", check40(tr, out))
    if "check36" in secs:
        save(out, "check36", response_model(tr))
    if "kindalt" in secs:
        save(out, "kindalt", kind_alt(tr))
    if "update" in secs:
        save(out, "update", update(tr))
    if "checks19_22" in secs:
        save(out, "check19", check19(tr, out))
        save(out, "check20", check20(inp, tr, ch, games))
        save(out, "check21", check21(tr, ch, pl.read_parquet(base / "l2m.parquet")))
        save(out, "check22", check22(inp, tr, out, games, ch))
    if "checks23_25" in secs:
        save(out, "checks23_25", checks23_25(tr, ch, tg, out))
    if "check26" in secs:
        save(out, "check26", check26(inp, tr, tg))
    if "check27" in secs:
        save(out, "check27", check27(tr, pn))
    if "check28" in secs:
        save(out, "check28", check28(tr))
    if "checks29_31" in secs:
        save(out, "checks29_31", checks29_31(tr, pn))
    if "check32" in secs:
        save(out, "check32", check32(tr, pn, games))


if __name__ == "__main__":
    main(sys.argv[1:])
