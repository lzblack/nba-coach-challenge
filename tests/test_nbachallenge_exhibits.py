"""Tests for nbachallenge.exhibits: formatting and a table from result dictionaries."""

import polars as pl

from nbachallenge import exhibits as x


def test_est_and_md() -> None:
    assert x.est((-0.0125, 0.0061, 0.04)) == "-0.013 (0.006)"
    assert x.md("T", ["a", "b"], [["1", "2"]], "n").splitlines() == ["**T**", "", "| a | b |", "| --- | --- |", "| 1 | 2 |", "", "n"]


def test_no_table_note_uses_a_semicolon_or_an_empty_list() -> None:
    assert x._and(["a"]) == "a" and x._and(["a", "b", "c"]) == "a, b and c"
    assert ";" not in x.RULES


def test_trials_table_lists_seasons_and_totals() -> None:
    lead = {"by_season": [{"season": "2019-20", "hit": 1, "miss": 1, "fa": 2, "cr": 10}], "hit": 1, "miss": 1, "fa": 2, "cr": 10, "miss_share": 0.5}
    c3 = {"lead: challenge and timeout held": lead, "17 challenge held": lead, "16 Observable misses only": lead}
    t = x.table_trials(c3)
    assert t.startswith("**Table 2.") and "| Incorrect | Hit: 1 | Miss: 1 |" in t and "| Correct | False alarm: 2 | Correct rejection: 10 |" in t
    assert "| 2019-20 | 1 | 1 | 2 | 10 | 50.0 |" in t and "| All (main) | 1 | 1 | 2 | 10 | 50.0 |" in t


def test_challenges_table() -> None:
    ch = pl.DataFrame({"season": ["2019-20", "2019-20", "2026-27"], "won": [True, False, True], "ctype": ["foul", "oob", "foul"], "source": ["official", "pbp", "official"]})
    t = x.table_challenges(ch)
    assert "| 2019-20 | 2 | 50.0 | 50 | 50 | 0 | 50 |" in t and "2026-27 (to 2026-11-28; Appendix E only)" in t


def test_variants_table_skips_check_8_entries() -> None:
    fit = {"sd_d": 0.01, "lr_sd_d": 0.1, "p_sd_d": 0.4, "sd_c": 0.15, "lr_sd_c": 12.0, "p_sd_c": 0.0002, "th": [0] * 10, "lr_vs_main": None}
    v = {"main": fit, "3 ratio": fit, "8 split-half covariances": {"cov_hit": 0.1, "cov_fa": 0.01, "cov_hit_fa": 0.001},
         "8 null (coach labels permuted within season, 200 draws)": {k: {"p_ge": 0.5} for k in ("cov_hit", "cov_fa", "cov_hit_fa")}}
    t = x.table_variants(v)
    assert "| Ratio |" in t and "| 3 ratio |" not in t and "8 null" not in t.split("\n\n")[0]


def _r(r: float, p: float = 0.5) -> dict:
    return {"r": r, "p": p, "null_95": 0.15, "coaches": 59.0}


def _ci(m: float) -> dict:
    return {"sd_success": 0.05, "mean": m, "lo": m - 0.1, "hi": m + 0.1}


def test_record_table_has_persistence_reliability_and_cross_measures() -> None:
    a = {"season_corr_success": {"corr": 0.003, "lo": -0.14, "hi": 0.15, "pairs": 147}, "season_corr_frequency": {"corr": 0.678, "lo": 0.58, "hi": 0.76, "pairs": 147},
         "success_coach_id": {"tau": 0.018, "lo": 0.0, "hi": 0.039}, "frequency_coach_id": {"tau": 0.083, "lo": 0.068, "hi": 0.108}, "success_coach_50plus": {"tau": 0.017, "lo": 0.0, "hi": 0.037}}
    m = {"reliability success": _r(0.218, 0.02), "reliability success, coaches with 50 or more challenges": _r(0.025, 0.75), "reliability frequency": _r(0.69, 0.0), "reliability catch rate": _r(0.025), "reliability false-alarm rate": _r(0.061),
         "23 success vs catch rate": _r(0.015), "23 success vs false-alarm rate": _r(0.092), "23 success vs frequency": _r(0.087), "23 catch rate vs frequency": _r(0.171, 0.058),
         "23 success vs EB threshold (full sample)": -0.012, "25 success vs net value (rank)": _r(0.012), "25 catch rate vs net value (rank)": _r(-0.006), "splits": 50, "perms": 500}
    t = x.table_record(a, m)
    assert "| Success rate | +0.003 | +0.218** | 0.018 |\n|  | [-0.140, +0.150] |  | [0.000, 0.039] |" in t
    assert "| Challenge frequency | +0.678 | +0.690*** | 0.083 |\n|  | [+0.580, +0.760] |  | [0.068, 0.108] |" in t
    assert "| Hit rate (last two minutes) |  | +0.025 |  |" in t
    assert "| Hit rate and frequency |  | +0.171* |  |" in t
    assert "p = " not in t.split("\n\n")[1] and "(* p < 0.10, ** p < 0.05, *** p < 0.01)" in t


def test_model_table_has_stars_and_intervals_below_the_estimates() -> None:
    prof = [[0.0, 4.0], [0.1, 0.0], [0.2, 4.0]]
    fit = {"mu_d": 1.4, "mu_c": 0.7, "sd_d": 0.09, "p_sd_d": 0.404, "sd_c": 0.118, "p_sd_c": 0.011, "trials": 5163, "incorrect": 513, "coaches": 61}
    rate = {"H": 0.5, "F": 0.1}
    fit |= {"profile_sd_d": prof, "profile_sd_c": prof}
    t = x.table_model({"lead": fit | {"rates": {k: rate for k in ("mean", "c-1sd", "c+1sd")}}, "beside": fit})
    assert "| SD of threshold c across coaches | 0.118** | 0.118** |\n|  | [0.00, 0.20] | [0.00, 0.20] |" in t
    assert "| SD of skill d' across coaches | 0.090 | 0.090 |" in t
    assert "| p-value, no differences in skill | 0.404 | 0.404 |" in t and "| p-value, no differences in threshold | 0.011 | 0.011 |" in t
    assert "one-sided 95% upper bound of the SD of skill is 0.17" in t


def test_rejection_table_has_standard_errors_below_the_estimates() -> None:
    e = {"correct": [-0.02, 0.009, 0.04], "incorrect": [-0.058, 0.039, 0.14]}
    c2 = {k: {"prev_fail": e, "n": 4935} for k, _ in x.ROWS2}
    c2 |= {"9 placebo: next challenge's outcome, with the previous one": {"lead_fail": e, "n": 4728}, "10 opponent failed in the game of the own previous challenge": {"opp_prev_fail0": e, "n": 1},
           "10 opponent failed or won earlier in this game": {"opp_fail_now": e, "n": 1}, "fixed choice 3: any failure in the immediately previous game": {"fpg": e, "n": 1}, "full-game baseline": {"prev_fail": [-0.027, 0.007, 0.0]}}
    d = {"diff": {k: [0.1, 0.0, 0.2] for k in "HFdc"}}
    c2 |= {f"rates by previous outcome, {k}": d for k in ("lead", "before 2023-24", "from 2023-24")}
    sh = {f"{a}:{b}": {"est": 0.118, "se": 0.066, "p": 0.075} for a in "cd" for b in ("prev_fail", "prev_fail_early", "prev_fail_late", "lead_fail_early", "lead_fail_late")}
    t = x.table_rejection(c2, {k: {"shifts": sh, "trials": 4935} for k in ("all seasons", "by era", "by era with the placebo")})
    assert "| Main specification | -0.020** | -0.058 | 4,935 |\n|  | (0.009) | (0.039) |  |" in t
    assert "| All seasons | +0.118* | +0.118* | 4,935 |\n|  | (0.066) | (0.066) |  |" in t and "LR p" not in t


def test_robustness_table_lists_variants_and_the_persistence_test() -> None:
    fit = {"sd_d": 0.019, "lr_sd_d": 0.05, "p_sd_d": 0.41, "sd_c": 0.153, "lr_sd_c": 12.65, "p_sd_c": 0.0002, "th": [0] * 14, "lr_vs_main": None}
    v = {"main": fit, "3 unequal variances, ratio 0.8": fit}
    c20 = {"model_without": fit, "lead_trials_dropped": 107, "may_depend_with_report": 45}
    c26 = {"without both": fit, "after_ejection": {"trials": 32}, "omicron": {"trials": 177}}
    m = {"24 none": _ci(0.0), "24 thresholds (sd of c 0.146)": _ci(0.211), "24 skill sd 0.25": _ci(0.45), "24 skill sd 0.30": _ci(0.539), "24 thresholds and skill sd 0.30": _ci(0.593)}
    power = {"0.2": {"power": 0.48, "reps": 100}, "0.3": {"power": 0.89, "reps": 100}}
    t = x.table_robust(v, c20, c26, m, power, {"corr": 0.003, "lo": -0.14, "hi": 0.15})
    assert "| Unequal variances, ratio 0.8 | 0.019 | 0.153*** |" in t and "| 3 unequal" not in t and "| Without 45 games whose report may depend on a challenge (107 opportunities) |" in t
    assert "| Without stand-in coaches (32 + 177 opportunities) |" in t
    assert "+0.450 (+0.350 to +0.550) with skill SD 0.25" in t and "89% if the true SD is 0.3" in t
    assert "with thresholds alone" in t
    assert not t.split("\n\n")[2].startswith("*")  # Markdown reads a leading star as a bullet


def test_value_and_data_check_tables() -> None:
    row = {"L": "implied", "sd_value_threshold": 0.036, "sd_value_skill": {"estimate": 0.03, "0.1": 0.156, "0.25": 0.382, "0.3": 0.454}, "break_even_sd_skill": 0.023, "gain_optimal_per_ts": 0.025}
    lead = {"implied_cost_mean": 0.453, "implied_cost_median": 0.336, "implied_share_of_G": 0.258, "implied_cost_by_kind": {"foul": 0.352, "oob": 1.039}, "by_cost": [row, row | {"L": "0.10"}]}
    c19 = {"lead: corrected foul 2 x FT%": lead, "beside: corrected foul 2 x FT% + a possession": lead}
    c22 = {"option_value_mean": 0.037, "timeout_points": 0.015, "timeout_points_ci": [-0.261, 0.291], "all games, logit": {"points": 0.031, "ci": [-0.37, 0.432], "games": 4314}, "implied_timeout_points": 0.416, "observed_miss_share": 0.417,
           "optimal_miss_share_external (timeout + option value)": {"L": 0.052, "miss_share": 0.077}, "optimal_miss_share_ci high": {"L": 0.328, "miss_share": 0.37}}
    t = x.table_value(c19, c22)
    assert "| implied | 0.036 | 0.030 | 0.382 | 0.023 | +0.025 |" in t and "0.453" in t
    c20 = {"report_by_rule": [[False, False, 5517], [False, True, 3], [True, False, 5], [True, True, 2764]], "may_depend_with_report": 45, "may_depend_without_report": 154}
    c21 = {"lead_challenges": [{"won": False, "n": 412, "with_row": 362, "share_with_row": 0.879, "agree": 0.989}, {"won": True, "n": 295, "with_row": 41, "share_with_row": 0.139, "agree": 0.024}]}
    c26 = {"ejections": 535, "after_ejection": {"trials": 32, "hit": 1, "fa": 1}, "omicron": {"trials": 177, "hit": 8, "fa": 8}}
    t = x.table_data_checks(c20, c21, c26)
    assert "2,764 of the 2,769 games with a report" in t and "| Failed | 412 | 362 | 0.989 |" in t and "| Successful | 295 | 41 | not comparable |" in t


def test_era_table() -> None:
    def r(pre: float, post: float, diff: float) -> dict:
        return {"pre": {"n": 3356, "prev_fail": {"correct": [pre, 0.01, 0.0]}}, "post": {"n": 2671, "prev_fail": {"correct": [post, 0.007, 0.0]}},
                "all": {"pf_era2": {"correct": [diff, 0.01, 0.0]}}}
    c28 = {k: r(-0.024, -0.002, 0.022) for k, _ in x.ERA_ROWS}
    e = {"pre base": {"n": 3356}, "pre log": {"pf_lx": {"correct": [-0.019, 0.012, 0.1]}}, "all era log": {"pf_era2": {"correct": [0.034, 0.015, 0.0]}}}
    c27 = {"exp_n": e, "exp_s": e, "challenges per coach-game": {"era": [{"era2": False, "coach_games": 8554, "per_coach_game": 0.306},
                                                                        {"era2": True, "coach_games": 7023, "per_coach_game": 0.636}]}}
    t = x.table_era(c27, c28)
    assert "| Main specification | -0.024*** (0.010) | -0.002*** (0.007) | +0.022*** (0.010) | 3,356 | 2,671 |" in t
    assert "| Coach-by-team effects |" in t and "-0.019 (0.012) (interaction)" in t and "+0.034*** (0.015)" in t and x.STARS_NOTE in t
    assert "0.306 challenges per game before 2023-24 and 0.636 from 2023-24" in t


def test_persistence_table() -> None:
    def w(b: float) -> dict:
        return {"correct": [b, 0.01, 0.1], "incorrect": [0.0, 0.05, 0.9]}
    win = {"n": 6024, **{f"pf_{k}": w(-0.015) for k, _ in x.GAP_ROWS}}
    full = {"n": 15015, **{f"pf_{k}": [-0.024, 0.011, 0.03] for k, _ in x.GAP_ROWS}}
    slope = {"n": 6024, "pf_lgap": w(-0.002)}
    sd = {"diff": {"c": [0.185, 0.039, 0.361], "d": [-0.116, -0.467, 0.202]}}
    lag = [{"lag": 1, "fail": [-0.025, 0.011], "succ": [-0.001, 0.012], "diff": [-0.024, 0.011, 0.03]}]
    base = {"n": 8157, "prev_fail": [-0.025, 0.010, 0.01]}
    dirt = {"coaches": 59, "mean_s": 0.011, "share_pos": 0.54, "wilcoxon_p": 0.049, "perm_p": 0.095}
    c = {}
    for lab in ("all seasons", "before 2023-24"):
        c |= {f"30 trials by gap, {lab}": win, f"30 full-game by gap, {lab}": full, f"30 trials slope in log gap, {lab}": slope,
              f"30 rates gap 1, {lab}": sd, f"30 rates gap 2+, {lab}": sd, f"29 full-game lags, {lab}": lag, f"31 direction test, {lab}": dirt}
    c |= {"30 full-game baseline, before 2023-24": base, "30 full-game baseline, from 2023-24": base | {"prev_fail": [-0.034, 0.009, 0.0]}}
    t = x.table_gap(c)
    assert "| 1 | -0.015 (0.010) | -0.015 (0.010) | -0.024** (0.011) | -0.024** (0.011) |" in t
    assert "| 7 or more |" in t and "| Slope in log games since | -0.002 (0.010) | -0.002 (0.010) |  |  |" in t
    assert "-0.034 (0.009) from 2023-24" in t and "*** p < 0.01" in t and "(one-sided permutation p = 0.095)" in t
    assert "one-sided Wilcoxon signed-rank test across coaches, which is the test used in the original paper, is 0.049 for all seasons" in t


def test_wilcoxon_sentence_follows_the_five_percent_level() -> None:
    s = x.wilcoxon_sentence(0.0308, 0.5457)
    assert "across coaches (p = 0.031), which is the test used in the original paper. It is not significant before 2023-24 (p = 0.546)." in s
    assert "significant" not in x.wilcoxon_sentence(0.06, 0.5) and "significant" not in x.wilcoxon_sentence(0.03, 0.04)


def test_profile_bounds_are_interpolated_between_grid_points() -> None:
    prof = [[0.01, 0.21], [0.05, 0.0], [0.1, 0.36], [0.2, 2.11], [0.25, 3.48], [0.275, 4.28]]
    lo, hi = x.profile_bounds(prof, 3.84)
    assert lo == 0.0 and abs(hi - (0.25 + 0.025 * (3.84 - 3.48) / (4.28 - 3.48))) < 1e-9
    assert abs(x.profile_bounds(prof, 2.706)[1] - (0.2 + 0.05 * (2.706 - 2.11) / (3.48 - 2.11))) < 1e-9
    prof_c = [[0.01, 9.25], [0.05, 4.58], [0.1, 0.81], [0.2, 2.14], [0.25, 6.13]]
    lo_c, hi_c = x.profile_bounds(prof_c, 3.84)
    assert abs(lo_c - (0.05 + 0.05 * (4.58 - 3.84) / (4.58 - 0.81))) < 1e-9 and abs(hi_c - (0.2 + 0.05 * (3.84 - 2.14) / (6.13 - 2.14))) < 1e-9


def test_figure_block_embeds_each_image_under_its_caption():
    block = x.figure_block()
    for n, f in [(1, "figure1_persistence"), (2, "figure2_coaches"), (3, "figure3_lags")]:
        cap = block.index(f"**Figure {n}.**")
        img = block.index(f"![Figure {n}](fig/{f}.png)")
        assert cap < img
    assert block.index("![Figure 1]") < block.index("**Figure 2.**") < block.index("![Figure 2]") < block.index("**Figure 3.**")
    assert x.same_direction(COACHES) == (2, 3, 1, 2)


COACHES = pl.DataFrame({"hit": [0.1, -0.2, 0.3], "fa": [0.02, 0.01, 0.01], "n_incorrect": [12, 10, 5], "n": [90, 80, 40]})


def test_coach_rates_are_net_of_the_season_kind_average_and_drop_coaches_with_few_incorrect_calls():
    rows = []
    for coach, hits, fas in ((1, 5, 1), (2, 0, 0)):  # ten calls of each truth would hide the small-count rule
        rows += [{"coach_id": coach, "season": "a", "kind": "foul", "signal": True, "challenged": k < hits} for k in range(5)]
        rows += [{"coach_id": coach, "season": "a", "kind": "foul", "signal": False, "challenged": k < fas} for k in range(4)]
    rows += [{"coach_id": 3, "season": "b", "kind": "foul", "signal": s, "challenged": True} for s in (True, False)]
    r = x.coach_rates(pl.DataFrame(rows)).sort("hit")
    assert r["n_incorrect"].to_list() == [5, 5] and r["n"].to_list() == [9, 9]
    assert [round(v, 6) for v in r["hit"]] == [-0.5, 0.5] and [round(v, 6) for v in r["fa"]] == [-0.125, 0.125]


def test_stars_follow_the_ten_five_one_convention():
    assert x.stars(0.009) == "***" and x.stars(0.01) == "**" and x.stars(0.049) == "**"
    assert x.stars(0.05) == "*" and x.stars(0.099) == "*" and x.stars(0.10) == "" and x.stars(None) == ""


def test_est_adds_stars_only_when_asked_and_a_p_value_is_there():
    assert x.est([-0.0178, 0.0087, 0.0407]) == "-0.018 (0.009)"
    assert x.est([-0.0178, 0.0087, 0.0407], stars=True) == "-0.018** (0.009)"
    assert x.est([-0.0178, 0.0087], stars=True) == "-0.018 (0.009)"


def test_sd_cells_report_p_with_equals_sign_and_no_lr() -> None:
    fit = {"sd_d": 0.01, "lr_sd_d": 0.1, "p_sd_d": 0.4, "sd_c": 0.15, "lr_sd_c": 12.0, "p_sd_c": 0.0002}
    assert x._sd(fit, "d") == "0.010 (p = 0.400)" and x._sd(fit, "c") == "0.150 (p < 0.001)"


def _fit(sd_d: float, sd_c: float, n_th: int = 14, **kw: float) -> dict:
    return {"sd_d": sd_d, "sd_c": sd_c, "lr_sd_d": 0.33, "lr_sd_c": 10.51, "th": [0] * n_th, **kw}


def test_record_checks_table_b2() -> None:
    m = {"perms": 500, "reliability success": {"r": -0.1608, "p": 0.0, "coaches": 61.0},
         "reliability success, coaches with 50 or more challenges": {"r": 0.0623, "p": 0.474, "coaches": 48.0},
         "reliability catch rate": {"r": 0.0043, "p": 0.956, "coaches": 41.0}, "23 success vs EB threshold (full sample)": 0.164}
    a = {"two_way_success": {"oos_season": 0.0873, "oos_team": 0.0849, "oos_coach": 0.0773}, "two_way_any": {"oos_season": 0.0570, "oos_team": 0.0766, "oos_coach": 0.0795}}
    t = x.table_record_checks(m, a)
    assert t.startswith("**Table B.2.")
    assert "| Split-half correlation of the success rate, all coaches | -0.161 (p < 0.002) |" in t
    assert "| Split-half correlation of the success rate, coaches with 50 or more challenges | +0.062 (p = 0.474) | 48 coaches |" in t
    assert "| Split-half correlation of the hit rate | +0.004 (p = 0.956) |" in t
    assert "| Out-of-sample R-squared of the success rate, season and coach effects | 0.077 |" in t
    assert "| Out-of-sample R-squared of challenge frequency, season effects only | 0.057 |" in t


def test_threshold_checks_table_c2() -> None:
    prof = [[0.1, 0.36], [0.175, 1.55], [0.2, 2.11], [0.25, 3.48], [0.275, 4.28], [0.3, 5.15]]
    c1 = {"lead": {"sd_c": 0.1363, "lr_sd_c": 10.508, "sd_d": 0.0474, "lr_sd_d": 0.333, "profile_sd_d": prof, "trials": 5114}}
    v = {"main": _fit(0.047, 0.136), "2 subtype item effects on d' and c": _fit(0.04, 0.13, 20, lr_vs_main=19.27),
         "2 difficulty label on d' and c": _fit(0.04, 0.13, 16, lr_vs_main=1.83), "6 situation shifters on c (margin, minutes left, timeouts held)": _fit(0.05, 0.13, 17, lr_vs_main=78.44),
         "33 timeouts held": {"c_shift_per_timeout": -0.2254, "lr_1df": 15.31}, "5 grouping by team instead of coach": {"loglik_minus_main": -0.697},
         "5 grouping by coach-team spell": {"loglik_minus_main": -1.535}, "2 difficulty labels": {"other": 3, "missing": 251}, "5 team shifts on c only": _fit(0.0, 0.0, 43, lr_vs_main=48.91),
         "8 split-half covariances": {"cov_hit_fa": 6.18e-05}, "8 null (coach labels permuted within season, 200 draws)": {"cov_hit_fa": {"q05": -0.0018, "q95": 0.00171}, "cov_fa": {"p_ge": 0.135}},
         "8 model-implied (50 simulations each)": {"thresholds only": {"cov_hit_fa": 0.00116}, "skill sd 0.3": {"cov_hit_fa": -0.000176}}}
    power = {"0.3 rho -0.5": {"sd_d": 0.3, "rho": -0.5, "reps": 100, "power": 0.48}, "0.3 rho +0.5": {"sd_d": 0.3, "rho": 0.5, "reps": 100, "power": 0.82}}
    c39 = {"season on d": _fit(0.052, 0.1351, 20, lr_vs_main=20.30)}
    corr = {"corr": -0.0424, "lo": -0.2405, "hi": 0.1747}
    val = {"previous-season ratings (lead)": {"sd_quality": 2.49, "correlations": {"c_eb": corr, "frequency": {"corr": 0.077, "lo": -0.248, "hi": 0.338}}},
           "same-season ratings": {"sd_quality": 0.88, "correlations": {"c_eb": {"corr": 0.059, "lo": -0.072, "hi": 0.292}, "frequency": {"corr": 0.319, "lo": -0.487, "hi": 0.785}}}}
    c19 = {"lead: corrected foul 2 x FT%": {"by_cost": [{"L": "0.10", "sd_value_skill": {"estimate": 0.9}}, {"L": "implied", "sd_value_skill": {"estimate": 0.0703}}]}}
    mf = {"slope": 0.0092, "lo": -0.0617, "hi": 0.1082, "bench": {"B": {"mean": -0.0191}, "C": {"mean": 0.0052}}}
    t = x.table_threshold_checks(c1, v, power, c39, val, c19, mf)
    assert t.startswith("**Table C.2.")
    assert "| SD of threshold c | 0.136 | LR 10.51 |" in t
    assert "2.11 at 0.20; 3.48 at 0.25; 4.28 at 0.275" in t
    assert "48 of 100 at correlation -0.5; 82 of 100 at correlation +0.5" in t
    assert "| Subtype item effects on d' and c | LR 19.3 (6 df) |" in t
    assert "LR 20.3 (6 df) | SD of c 0.135, SD of d' 0.052 |" in t
    assert "| Team shifts of c | LR 48.9 (29 df) |" in t
    assert "3 calls are not labeled observable. 251 calls without a label count as observable" in t
    assert "| +0.00006 | thresholds alone +0.0012; skill SD 0.3 -0.0002; null 95% -0.0018 to +0.0017 |" in t
    assert "| -0.04 (-0.24 to +0.17) |" in t
    assert "| +0.009 (-0.062 to +0.108) | thresholds alone -0.019; skill SD 0.3 +0.005 |" in t
    assert "| 0.070 points per team-season |" in t


def test_failure_checks_table_d4() -> None:
    def s(e: float, se: float, p: float | None = None) -> dict:
        return {"est": e, "se": se, "p": p}
    c36 = {"by era": {"shifts": {"c:prev_fail_early": s(0.1277, 0.0889, 0.1513), "c:prev_fail_late": s(0.0667, 0.1011, 0.5097)}},
           "by era with the placebo": {"shifts": {"c:lead_fail_early": s(-0.0024, 0.094), "c:lead_fail_late": s(-0.0906, 0.108)}}}
    g = {"pf_g2": [-0.0486, 0.0128, 0.0], "pf_g3": [0.026, 0.01955, 0.18], "pf_g46": [-0.0457, 0.0216, 0.03], "pf_g7": [-0.0492, 0.0294, 0.09]}
    lag = lambda f, sc: [{"lag": 1, "fail": [f, 0.0109], "succ": [sc, 0.0115]}]  # noqa: E731
    c = {"30 rates gap 1, all seasons": {"diff": {"c": [0.0384, -0.1144, 0.2036]}}, "30 rates gap 2+, all seasons": {"diff": {"c": [0.1697, 0.0118, 0.3336]}},
         "30 full-game by gap, all seasons": g, "30 trials slope in log gap, all seasons": {"pf_lgap": {"correct": [0.0006, 0.0106, 0.95]}},
         "29 full-game lags, all seasons": lag(-0.0284, -0.0028), "29 full-game lags, before 2023-24": lag(-0.0376, -0.0287)}
    pf = lambda e, se: {"prev_fail": {"correct": [e, se, 0.04]}}  # noqa: E731
    c2 = {"10 opponent failed or won earlier in this game": {"opp_fail_now": {"correct": [-0.0093, 0.00995, 0.35]}},
          "10 full-game opponent (both challenged)": {"test_0": [-0.0193, 0.0134, 0.149]}, "11 margin (clipped, squared, ahead) and seconds left": pf(-0.0191, 0.0088),
          "11 |margin| <= 3": pf(-0.0274, 0.0113), "11 home games": pf(-0.021, 0.0095) | {"at_home": {"correct": [0.005, 0.009, 0.606], "incorrect": [0.094, 0.045, 0.039]}},
          "11 challenge rates at home": [[0, False, 90, 0.09], [1, False, 90, 0.095], [0, True, 10, 0.55], [1, True, 10, 0.64]],
          "33 two timeouts held as a control": pf(-0.018, 0.0087), "33 two timeouts held as a control, before 2023-24": pf(-0.0277, 0.0121),
          "beside: challenge held (17/fixed choice 2)": pf(-0.016, 0.0083), "16 misses graded Observable only": pf(-0.0178, 0.0087),
          "rates by previous outcome, before 2023-24": {"table": [{"prev": "fail", "c": 0.6905}, {"prev": "success", "c": 0.5337}]},
          "rates by previous outcome, from 2023-24": {"table": [{"prev": "fail", "c": 0.4651}, {"prev": "success", "c": 0.418}]}}
    c26 = {"claim 2 without both": pf(-0.0177, 0.0089)}
    era = lambda e, p: {"all": {"pf_era2": {"correct": [e, 0.015, p]}}}  # noqa: E731
    c28 = {"1b previous outcome = most recent challenge, the game included": era(0.0333, 0.0286), "2 coaches seen in both eras": era(0.0296, 0.0222)}
    c27 = {"exp_s": {"all era log": {"pf_era2": {"correct": [0.0423, 0.0154, 0.0062]}}, "pre log": {"pf_lx": {"correct": [-0.0355, 0.0182, 0.05]}}},
           "challenges per coach-game": {"era": [{"era2": False, "per_coach_game": 0.3052}, {"era2": True, "per_coach_game": 0.6318}]}}
    ap = {"ex_ante": {"auc": 0.6523}, "outcome_bias": {"tercile": {"low": [-0.0048, 0.013], "mid": [-0.0585, 0.012], "high": [-0.0218, 0.011]}, "high_minus_low": [-0.017, 0.0182, 0.35]},
          "review_labels": {"all": {"stands": [-0.0252, 0.0076], "support": [-0.0300, 0.0082]}}}
    fg = lambda pm: {"base": {"n": 5462, "prev_miss": pm}, "with previous outcome": {"prev_miss": [-0.0644, 0.041, 0.1]}, "placebo": {"next_miss": [0.062, 0.0558, 0.27]}, "share with a miss": 0.037}  # noqa: E731
    c32 = {"full game, lead, all seasons": fg([-0.0598, 0.0401, 0.14]), "full game, lead, before 2023-24": fg([-0.0519, 0.0376, 0.17]), "full game, lead, from 2023-24": fg([-0.059, 0.073, 0.42]),
           "window, all seasons": {"prev_miss": {"correct": [-0.0153, 0.027, 0.57]}}, "window rates, all seasons": {"diff": {"c": [0.1462, -0.3095, 0.8268]}}}
    t = x.table_failure_checks(c36, c, c2, c26, c28, c27, ap, c32)
    assert t.startswith("**Table D.4.")
    assert "home minus away: +9.4 pp on incorrect calls (p = 0.039), +0.5 pp on correct calls (p = 0.606)" in t
    assert "| +0.128 (0.089; p = 0.151) | placebo -0.002 |" in t
    assert "| +0.038 (-0.114 to +0.204) |" in t
    assert "| Full game, 2 games since the failure | -4.9 pp (1.3) |" in t
    assert "| -1.9 pp (1.3) |" in t
    assert "| +3.3 pp (p = 0.029) |" in t
    assert "0.305 before 2023-24; 0.632 from 2023-24" in t
    assert "| 0.69 before 2023-24; 0.47 from 2023-24 | after a success 0.53 and 0.42 |" in t
    assert "by tercile" not in t  # Table D.3 holds the comparison by the predicted chance
    assert "| failure -2.8 pp (1.1); success -0.3 pp (1.1) |" in t
    assert "| 5,462 | 3.7% follow" in t
    assert "| +0.15 (-0.31 to +0.83) |" in t


def test_error_checks_table_e3() -> None:
    w = lambda e, se: {"correct": [0.0, 0.01, 0.9], "incorrect": [e, se, 0.5]}  # noqa: E731
    c3 = {"18 conditions, wrong x kind": {"pen_foul": w(0.0262, 0.0563), "busy2": w(0.0491, 0.0441), "last30": w(0.0408, 0.0395), "behind": w(0.0323, 0.0321)}}
    b = lambda e, se, p: {"est": e, "se": se, "p": p}  # noqa: E731
    c40 = {"within coach, cost external": {"trials": 3656, "coach_seasons": 152, "coaches": 50, "imbalance": b(-0.0016, 0.0351, 0.964), "incorrect share": b(-0.0125, 0.0391, 0.7497)},
           "within coach, cost implied": {"imbalance": b(-0.027, 0.0348, 0.4396)}}
    c2 = {"14 cost": {"extra_misses": 0.00698, "extra_misses_ci": [0.01894, -0.00498], "per_team_season_games": 6.91, "points_per_team_season": 0.0847}}
    up = {"counts": {"miss_share": 0.3977}, "counts_2026_27": {"trials": 131}, "model": {"sd_d": 0.00366, "sd_c": 0.1447}, "lpm": {"prev_fail": {"correct": [-0.0168, 0.0086, 0.05]}}}
    t = x.table_error_checks(c3, c40, c2, up)
    assert t.startswith("**Table E.3.")
    assert "| Challenging incorrect calls: a foul by a team in the penalty | +2.6 pp (5.6) |" in t
    assert "| -0.027 (0.035; p = 0.440) |" in t
    assert "| 3,656 opportunities | 152 coach-seasons of 50 coaches |" in t
    assert "| 0.007 (-0.005 to 0.019) |" in t
    assert "| 39.8% |" in t and "| 0.004 / 0.145 |" in t and "Response to a failure, window" not in t


def test_table_d3_reports_timing_and_the_chance_within_season() -> None:
    v = (-0.040, 0.010, 0.0001)
    t = {"n": 6646, "early": v, "late": (0.068, 0.025, 0.008), "late_minus_early": (0.108, 0.025, 0.00002)}
    third = {"n": 6034, "low": (0.010, 0.020, 0.6), "mid": (-0.029, 0.020, 0.1), "high": (-0.050, 0.019, 0.01), "high_minus_low": (-0.059, 0.027, 0.028)}
    c41 = {"prediction": {"draws": 100, "auc": 0.6548, "auc_extended": 0.6548, "auc_forward": 0.6419}, "all, within season": third, "fouls, within season": third, "timing": t,
           "timing, before 2023-24": t, "timing, from 2023-24": t, "timing, placebo": t, "all, slope within season beside timing": {"slope": (-0.008, 0.014, 0.55)},
           "against no challenge": {"n": 16276, "early failure": (-0.035, 0.011, 0.002), "late failure": (-0.006, 0.017, 0.73), "early success": (0.006, 0.012, 0.62),
                                    "late success": (-0.072, 0.022, 0.001), "early minus late failure": (-0.029, 0.017, 0.076)}}
    ap = {"review_labels": {"all": {"stands": v, "support": v, "test": (0.004, 0.008, 0.61)}}, "instruments": {"z1_F": 2.25, "z2_F": 0.32, "z2_n": 14110}}
    out = x.table_appendix(ap, c41)
    assert "| Challenge before the last two minutes | -0.040 (0.010) (p < 0.001); n 6,646 |" in out
    assert "| After a failure before the last two minutes / in them | -0.035 (0.011) (p = 0.002) / -0.006 (0.017) (p = 0.730); n 16,276 |" in out
    assert "| Highest minus lowest third | -0.059 (0.027) (p = 0.028) |" in out
