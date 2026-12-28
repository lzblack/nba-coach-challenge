"""The paper's tables (Markdown) and figures (PNG and PDF) from the results: <root>/pipeline/results/*.json,
challenges.parquet, team_games.parquet and trials.parquet.

Usage: python -I -m nbachallenge.exhibits data/challenges <output folder>
"""

import json
import math
import re
import sys
from pathlib import Path

import polars as pl

from nbachallenge import data as d
from nbachallenge import opportunities as op

RULES = ("Rules by season: from 2019-20, a coach has one challenge, and a failed challenge costs a timeout. From 2021-22, a coach can also challenge out-of-bounds calls in the last two minutes. "
         "From 2023-24, a successful first challenge earns a second. From 2024-25, an out-of-bounds review can also consider a nearby foul. From 2025-26, the Replay Center judges that foul.")


def num(x: float | None, d: int = 3) -> str:
    return "" if x is None else f"{x:.{d}f}"


STARS_NOTE = "* p < 0.10, ** p < 0.05, *** p < 0.01 (two-sided)."


def stars(p: float | None) -> str:
    """Significance stars at 10%, 5% and 1%."""
    if p is None:
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def wald_p(e: float, se: float) -> float:
    """Two-sided normal p value of e / se."""
    return math.erfc(abs(e / se) / math.sqrt(2))


def est(e: list | tuple, d: int = 3, stars: bool = False) -> str:
    """Estimate and standard error from (estimate, se, p, ...); with stars=True, stars from p when it is given."""
    mark = globals()["stars"](e[2]) if stars and len(e) > 2 else ""
    return f"{e[0]:+.{d}f}{mark} ({e[1]:.{d}f})"


def below(label: str, cells: list[tuple[str, str]], tail: list[str]) -> list[list[str]]:
    """Two table rows: the estimates, and what goes in parentheses or brackets under each."""
    return [[label, *(a for a, _ in cells), *tail], ["", *(b for _, b in cells), *("" for _ in tail)]]


def est_se(e: list | tuple, p: float | None = None) -> tuple[str, str]:
    """Estimate with stars, and its standard error in parentheses, from (estimate, se, p, ...); p overrides e[2]."""
    return f"{e[0]:+.3f}{stars(e[2] if p is None else p)}", f"({e[1]:.3f})"


def md(title: str, headers: list[str], rows: list[list[str]], notes: str) -> str:
    """A Markdown table under its title, with its notes; without a title, a further panel of the table above it."""
    out = ([f"**{title}**", ""] if title else []) + ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out + ["", notes])


def _and(xs: list[str]) -> str:
    """a, b and c."""
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def table_challenges(ch: pl.DataFrame) -> str:
    g = (ch.group_by("season").agg(pl.len().alias("n"), pl.col("won").mean().alias("won"), *[(pl.col("ctype") == k).mean().alias(k) for k in ("foul", "oob", "gt_bi")],
                                   pl.col("source").str.starts_with("pbp").mean().alias("pbp")).sort("season"))
    rows = [[s + (" (to 2026-11-28; Appendix E only)" if s == "2026-27" else ""), f"{n:,}", num(100 * w, 1), num(100 * f, 0), num(100 * o, 0), num(100 * b, 0), num(100 * p, 0)] for s, n, w, f, o, b, p in g.iter_rows()]
    return md("Table 1. Coach's challenges by season (regular season)", ["Season", "Challenges", "Overturned (%)", "Foul (%)", "Out of bounds (%)", "Goaltending or basket interference (%)", "Play-by-play only (%)"], rows,
              "Call types are percentages of all challenges in the season. The type is unknown for some challenges recorded only in the play-by-play. " + RULES)


def table_trials(c3: dict) -> str:
    lead = c3["lead: challenge and timeout held"]
    rows = [[r["season"], f"{r['hit']:,}", f"{r['miss']:,}", f"{r['fa']:,}", f"{r['cr']:,}", num(100 * r["miss"] / max(r["hit"] + r["miss"], 1), 1)] for r in lead["by_season"]]
    for lab, x in (("All (main)", lead), ("All, challenge held only", c3["17 challenge held"]), ("All, misses assessed Observable only", c3["16 Observable misses only"])):
        rows.append([lab, f"{x['hit']:,}", f"{x['miss']:,}", f"{x['fa']:,}", f"{x['cr']:,}", num(100 * x["miss_share"], 1)])
    four = [["Incorrect", f"Hit: {lead['hit']:,}", f"Miss: {lead['miss']:,}"], ["Correct", f"False alarm: {lead['fa']:,}", f"Correct rejection: {lead['cr']:,}"]]
    head = md("Table 2. Challenge opportunities in the last two minutes of L2M games", ["Panel A. The call was", "Challenged", "Not challenged"], four, "")
    return head + md("", ["Panel B. Season", "Hits", "Misses", "False alarms", "Correct rejections", "Incorrect calls missed (%)"], rows,
              "An opportunity is a foul or (from 2021-22) an out-of-bounds call against the team in the last two minutes of the fourth quarter or of overtime, in a game with an L2M report. "
              "In the main sample, the team held a challenge and a timeout. A challenged call is incorrect if it was overturned, and an unchallenged call is incorrect if the L2M report assesses it as incorrect.")


def _p(x: float) -> str:
    """A p-value with its relation sign, as JEBO papers write it: '= 0.705' or '< 0.001'."""
    return "< 0.001" if x < 0.001 else f"= {x:.3f}"


def _sd(r: dict, k: str) -> str:
    return f"{r['sd_' + k]:.3f} (p {_p(r['p_sd_' + k])})"


def _sd_stars(r: dict, k: str) -> str:
    return f"{r['sd_' + k]:.3f}{stars(r['p_sd_' + k])}"


def table_model(c1: dict) -> str:
    lead, bes = c1["lead"], c1["beside"]

    def region(r: dict, k: str) -> str:
        return "[{:.2f}, {:.2f}]".format(*profile_bounds(r[f"profile_sd_{k}"], 3.841))
    rows = [["Mean skill d' (reference cell)", num(lead["mu_d"]), num(bes["mu_d"])], ["Mean threshold c", num(lead["mu_c"]), num(bes["mu_c"])],
            *below("SD of skill d' across coaches", [(_sd_stars(lead, "d"), region(lead, "d")), (_sd_stars(bes, "d"), region(bes, "d"))], []),
            *below("SD of threshold c across coaches", [(_sd_stars(lead, "c"), region(lead, "c")), (_sd_stars(bes, "c"), region(bes, "c"))], []),
            ["p-value, no differences in skill", num(lead["p_sd_d"]), num(bes["p_sd_d"])], ["p-value, no differences in threshold", num(lead["p_sd_c"]), num(bes["p_sd_c"])],
            ["Opportunities", f"{lead['trials']:,}", f"{bes['trials']:,}"], ["Incorrect calls", str(lead["incorrect"]), str(bes["incorrect"])],
            ["Coaches", str(lead["coaches"]), str(bes["coaches"])]]
    note = ("The table reports maximum-likelihood estimates of the model in equation (3). The reference cell is a foul in regulation time in 2019-20. 95% confidence regions of the SDs, from the profile likelihood, are in brackets. "
            f"The p-values and stars are from likelihood-ratio tests of a zero SD, with an equal mixture of chi-square distributions with one and two degrees of freedom as the null distribution ({STARS_NOTE.replace(' (two-sided).', '')}). "
            f"In the main model, the one-sided 95% upper bound of the SD of skill is {profile_bounds(lead['profile_sd_d'], 2.706)[1]:.2f}. The correlation between skill and threshold is poorly determined, because the SD of skill is close to zero.")
    return md("Table 4. Coaches' skill and thresholds", ["", "Main: challenge and timeout held", "Challenge held"], rows, note)


def _vlab(lab: str) -> str:
    """A variant's row label without the internal check number ("3 unequal variances" -> "Unequal variances")."""
    if lab.startswith("without head coaches"):
        return "Without head coaches assigned from dated hiring and firing records"
    t = re.sub(r"^\d+ ", "", lab).replace("minutes left, timeouts held", "minutes and timeouts left").replace("without timeouts held", "without the number of timeouts")
    return t[:1].upper() + t[1:]


def table_variants(v: dict, c37: dict | None = None) -> str:
    rows = []
    for lab, r in v.items():
        if lab == "main" or "sd_d" not in r:  # check 8's entries are not model fits
            continue
        lr = r.get("lr_vs_main")
        cell = "" if lr is None else f"{lr:.1f} ({r.get('df_vs_main', len(r['th']) - len(v['main']['th']))} df)"
        if "loglik_minus_main" in r:
            cell = f"change in log likelihood {r['loglik_minus_main']:+.2f} (same parameters)"
        rows.append([_vlab(lab), _sd(r, "d"), _sd(r, "c"), cell])
    m = v["main"]
    rows.insert(0, ["Main", _sd(m, "d"), _sd(m, "c"), ""])
    t33 = v.get("33 timeouts held")
    tos = ""
    if t33:
        rt = {(a_, b_): (n_, r_) for a_, b_, n_, r_ in t33["rates"]}
        tos = (f" With one timeout left, coaches challenge {rt[(1, False)][1]:.1%} of correct and {rt[(1, True)][1]:.1%} of incorrect calls. With two, they challenge {rt[(2, False)][1]:.1%} and {rt[(2, True)][1]:.1%}. "
               f"The threshold shifts by {t33['c_shift_per_timeout']:+.3f} per timeout (LR {t33['lr_1df']:.2f}, 1 df)")
        if c37:
            tos += (f". If timeouts may shift both parameters, the shifts are {c37['c:to_left']['est']:+.3f} for c (standard error {c37['c:to_left']['se']:.3f}) and "
                    f"{c37['d:to_left']['est']:+.3f} for d' ({c37['d:to_left']['se']:.3f})")
        tos += "."
    sh = v["8 split-half covariances"]
    nul = v.get("8 null (coach labels permuted within season, 200 draws)", {})
    return md("Table C.1. Variants of the hierarchical model and split halves", ["Variant", "SD of coach d'", "SD of coach c", "LR against main"], rows,
              f"The p-values of the SDs are from the same tests as in Table 4. In the row on thresholds as choices, the SD of c is that of the log likelihood-ratio threshold.{tos} "
              f"Between random halves of each coach's opportunities, the covariance across coaches is {sh['cov_hit']:.4f} for hit rates, {sh['cov_fa']:.5f} for false-alarm rates and {sh['cov_hit_fa']:.5f} for one half's hit rate with the other half's false-alarm rate."
              + (f" With coach labels permuted within season, the p-values are {nul['cov_hit']['p_ge']:.2f}, {nul['cov_fa']['p_ge']:.3f} and {nul['cov_hit_fa']['p_ge']:.2f}." if nul else ""))


def table_accuracy(a: dict) -> str:
    labs = {"success_coach_id": "Success rate, coaches", "success_team": "Success rate, teams", "success_coach_50plus": "Success rate, coaches with 50 or more challenges",
            "success_coach_season": "Success rate, coach-seasons", "frequency_coach_id": "Challenge frequency, coaches", "frequency_team": "Challenge frequency, teams"}

    def h(k: str) -> list[str]:
        r = a[k]
        return [labs[k], str(r["k"]), f"{r['tau']:.3f} ({r['lo']:.3f} to {r['hi']:.3f})", f"{r['q']:.1f}", "< 0.001" if r["p"] < 0.001 else num(r["p"])]
    rows = [h(k) for k in ("success_coach_id", "success_team", "success_coach_50plus", "success_coach_season", "frequency_coach_id", "frequency_team")]
    t = a["at_threshold"]["meta"]
    pw = ", ".join(f"{x['power']:.0%} at a true SD of {x['tau']:.2f}" for x in a["power_coach"])
    tw = a["two_way_success"]
    ta = a.get("two_way_any")

    def pf(v: float) -> str:
        return "p < 0.001" if v < 0.001 else f"p = {v:.3f}"
    freq = "" if ta is None else (f"For challenge frequency, they are F({ta['df_coach']}, {ta.get('df_resid', '')}) = {ta['f_coach']:.2f} ({pf(ta['p_coach'])}) "
                                  f"and F({ta['df_team']}, {ta.get('df_resid', '')}) = {ta['f_team']:.2f} ({pf(ta['p_team'])}). ")
    notes = (f"Tau is the DerSimonian-Laird SD of the groups' true rates, with 95% Q-profile intervals, and Q is Cochran's heterogeneity statistic. These statistics are standard in meta-analysis. Here the Q test shows whether the rates differ across coaches or teams by more than chance would produce. Rates are adjusted as in Table 3. The power of the Q test across coaches is {pw}. "
             f"In a regression of success on coach and team effects, the test of coach effects is F({tw['df_coach']}, {tw.get('df_resid', '')}) = {tw['f_coach']:.2f} (p = {tw['p_coach']:.3f}) and that of team effects is F({tw['df_team']}, {tw.get('df_resid', '')}) = {tw['f_team']:.2f} (p = {tw['p_team']:.3f}). "
             + freq + f"A regression of the coaches' success rate on their challenge frequency has a slope of {t['slope']:+.3f} (standard error {t['se']:.3f}).")
    return md("Table B.1. Success rate and challenge frequency: heterogeneity across coaches and teams", ["Measure", "Groups", "SD of true rates, tau (95% Q-profile)", "Q", "p"], rows, notes)


ROWS2 = [("main", "Main specification"), ("beside: challenge held (17/fixed choice 2)", "Challenge held"), ("16 misses graded Observable only", "Misses assessed Observable only"),
         ("9 no coach effects", "No coach effects"), ("11 margin (clipped, squared, ahead) and seconds left", "Margin and seconds left"),
         ("11 |margin| <= 3", "Margin of 3 points or fewer"), ("12 before 2023-24", "Before 2023-24"), ("12 from 2023-24", "From 2023-24")]


def table_rejection(c2: dict, c36: dict | None = None) -> str:
    rows = []
    for k, lab in ROWS2:
        r = c2[k]["prev_fail"]
        rows += below(lab, [est_se(r["correct"]), est_se(r["incorrect"])], [f"{c2[k]['n']:,}"])
    pk = "9 placebo: next challenge's outcome, with the previous one"
    p = c2[pk]["lead_fail"]
    rows += below("Placebo: next challenge failed", [est_se(p["correct"]), est_se(p["incorrect"])], [f"{c2[pk]['n']:,}"])
    o = c2["10 opponent failed in the game of the own previous challenge"]["opp_prev_fail0"]
    rows += below("Opponent failed in that game", [est_se(o["correct"]), est_se(o["incorrect"])], [f"{c2['10 opponent failed in the game of the own previous challenge']['n']:,}"])
    o = c2["10 opponent failed or won earlier in this game"]["opp_fail_now"]
    rows += below("Opponent failed earlier in this game", [est_se(o["correct"]), est_se(o["incorrect"])], [f"{c2['10 opponent failed or won earlier in this game']['n']:,}"])
    f = c2["fixed choice 3: any failure in the immediately previous game"]["fpg"]
    rows += below("Failure in the immediately previous game", [est_se(f["correct"]), est_se(f["incorrect"])], [f"{c2['fixed choice 3: any failure in the immediately previous game']['n']:,}"])
    if c36:
        rows.append(["**Inside the hierarchical model**", "**Shift of threshold c**", "**Shift of skill d'**", ""])
        for lab, k, v_ in (("All seasons", "all seasons", "prev_fail"), ("Before 2023-24", "by era", "prev_fail_early"), ("From 2023-24", "by era", "prev_fail_late"),
                           ("Before 2023-24, with the placebo", "by era with the placebo", "prev_fail_early"),
                           ("Placebo before 2023-24: next challenge failed", "by era with the placebo", "lead_fail_early"),
                           ("Placebo from 2023-24: next challenge failed", "by era with the placebo", "lead_fail_late")):
            sc, sd_ = c36[k]["shifts"][f"c:{v_}"], c36[k]["shifts"][f"d:{v_}"]
            rows += below(lab, [est_se((sc["est"], sc["se"]), sc["p"]), est_se((sd_["est"], sd_["se"]), wald_p(sd_["est"], sd_["se"]))], [f"{c36[k]['trials']:,}"])
    b = c2["rates by previous outcome, lead"]["diff"]
    fg = c2["full-game baseline"]["prev_fail"]

    notes = ("Upper panel: linear probability model of challenging a call, equation (4). The columns show the change in the probability of challenging a correct and an incorrect call after a failed previous challenge, relative to a successful one. "
             "The previous challenge is the coach's last challenge in an earlier game of the season. Every row includes season, call-kind and coach effects and an overtime indicator, except where the row states otherwise. In the row on the game before, the comparison group also includes games without a challenge. Standard errors, clustered by coach, are in parentheses. "
             "Lower panel: shifts of c and d' after a failed previous challenge in the model of Table 4, with season effects on both. Standard errors are from the observed information. Stars are from a likelihood-ratio test for c and from a Wald test for d'. "
             + STARS_NOTE + f" The hit and false-alarm rates of all coaches together imply a change of {b['c'][0]:+.3f} in c (95% interval {b['c'][1]:+.3f} to {b['c'][2]:+.3f}) and of {b['d'][0]:+.3f} in d' ({b['d'][1]:+.3f} to {b['d'][2]:+.3f}). "
             f"Over whole games, the probability of any challenge changes by {est(fg)} after a failure.")
    return md("Table 6. Challenges after a failed previous challenge", ["Specification", "On correct calls", "On incorrect calls", "Opportunities"], rows, notes)


def table_cost_update(c2: dict, up: dict, power: dict | None) -> str:
    c = c2["14 cost"]
    v = c["values"]
    rows = [["Post-failure team-games in the last two minutes", f"{c['team_games']:,}"], ["Incorrect / correct challengeable calls per team-game", f"{c['incorrect_per_tg']:.3f} / {c['correct_per_tg']:.3f}"],
            ["Extra misses per team-game (95%)", f"{c['extra_misses']:.4f} ({c['extra_misses_ci'][1]:.4f} to {c['extra_misses_ci'][0]:.4f})"],
            ["Failed challenges avoided per team-game (95%)", f"{c['avoided_fa']:.4f} ({c['avoided_fa_ci'][1]:.4f} to {c['avoided_fa_ci'][0]:.4f})"],
            ["Value of a correction (points)", f"{c['value']:.2f} (FT {v['ftp']:.3f}, points per possession {v['ppp']:.3f})"],
            ["Points / wins per team-season", f"{c['points_per_team_season']:.3f} / {c['wins_per_team_season']:.4f} (win probability per point {v['win_slope']:.3f})"]]
    m = up["model"]
    rows += [["2026-27 update: opportunities (2026-27)", f"{up['counts']['trials']:,} ({up['counts_2026_27']['trials']})"], ["2026-27 update: miss share", num(up["counts"]["miss_share"])],
             ["2026-27 update: SD of d' / c", f"{_sd(m, 'd')} / {_sd(m, 'c')}"]]
    return md("Table E.2. Cost of restraint and the 2026-27 update", ["", ""], rows,
              "The costs are for the last two minutes of the main sample. The rows on the 2026-27 update add that season up to 28 November 2026. The value of a correction averages over the calls of these team-games, so it differs slightly from the average in Section 7. Points are converted into wins with a logistic regression of the home win on the margin two minutes before the end.")


def table_appendix(ap: dict, c41: dict) -> str:
    """Table D.3: which failures are followed by fewer challenges in the next game (check 41), the review labels and the
    instruments tried (check 15)."""
    def ep(v: list | tuple) -> str:
        return f"{est(v)} (p {_p(v[2])})"
    rl, ins, pr = ap["review_labels"], ap["instruments"], c41["prediction"]
    a, f, t, n = c41["all, within season"], c41["fouls, within season"], c41["timing"], c41["against no challenge"]
    sl, pl_ = c41["all, slope within season beside timing"], c41["timing, placebo"]
    rows = [["**By the time of the challenge: failure minus success**", ""],
            ["Challenge before the last two minutes", f"{ep(t['early'])}; n {t['n']:,}"], ["Challenge in the last two minutes or overtime", ep(t["late"])],
            ["Last two minutes minus before", ep(t["late_minus_early"])],
            ["The same before 2023-24 / from 2023-24", f"{ep(c41['timing, before 2023-24']['late_minus_early'])} / {ep(c41['timing, from 2023-24']['late_minus_early'])}"],
            ["Placebo, the coach's challenge in the next game: last two minutes minus before", ep(pl_["late_minus_early"])],
            ["**Against a previous game without a challenge**", ""],
            ["After a failure before the last two minutes / in them", f"{ep(n['early failure'])} / {ep(n['late failure'])}; n {n['n']:,}"],
            ["After a success before the last two minutes / in them", f"{ep(n['early success'])} / {ep(n['late success'])}"],
            ["Difference between the two failures", ep(n["early minus late failure"])],
            ["**By the predicted chance of success: failure minus success**", ""],
            ["Lowest / middle / highest third within season and call type", " / ".join(est(a[k]) for k in ("low", "mid", "high")) + f"; n {a['n']:,}"],
            ["Highest minus lowest third", ep(a["high_minus_low"])], ["Highest minus lowest third, fouls only", f"{ep(f['high_minus_low'])}; n {f['n']:,}"],
            ["Failure x rank of the predicted chance (per SD), beside failure x last two minutes", ep(sl["slope"])],
            ["AUC of the prediction / with the crew's earlier overturn rate and foul trouble / from earlier seasons only", f"{pr['auc']:.3f} / {pr['auc_extended']:.3f} / {pr['auc_forward']:.3f}"],
            ["**Review labels and instruments**", ""],
            ["Ruling Stands / Support Ruling (equality p)", f"{est(rl['all']['stands'])} / {est(rl['all']['support'])} (p = {rl['all']['test'][2]:.2f})"],
            ["Instrument Z1, Replay Center: first-stage F", f"{ins['z1_F']:.2f}"], ["Instrument Z2, league failure rate within a day: first-stage F", f"{ins['z2_F']:.2f} (n {ins['z2_n']:,})"]]
    return md("Table D.3. The response by type of failure, and two candidate instruments", ["", ""], rows,
              "The table shows linear probability estimates for any challenge in a coach-game, with coach, season and week effects and standard errors clustered by coach. The previous challenge came in the game before, except in the rows on review labels and instruments. "
              "The last two minutes are those of the fourth quarter and include overtime. The predicted chance is from a logistic regression on what was known before the review, fitted on other games and averaged over "
              f"{pr['draws']} random divisions of the games. The thirds are within season and call type. The placebo uses the coach's next challenge instead of the previous one. "
              "AUC is the chance that a successful challenge has a higher predicted chance than a failed one.")


def _ci3(c: dict, k: str = "corr") -> str:
    return f"{c[k]:+.3f} ({c['lo']:+.3f} to {c['hi']:+.3f})"


def _rp(r: dict, perms: int = 500) -> str:
    p = f"< {1 / perms:.3f}" if r["p"] < 1 / perms else f"= {r['p']:.3f}"
    return f"{r['r']:+.3f} (p {p})"


def table_record(a: dict, m: dict) -> str:
    """What a challenger's record shows (contribution 1): persistence, split-half reliability and heterogeneity of
    each measure, and how the success rate relates to the others (checks 23 and 25)."""
    none = ("", "")

    def ci(k: str) -> tuple[str, str]:
        r = a[k]
        return f"{r['corr']:+.3f}", f"[{r['lo']:+.3f}, {r['hi']:+.3f}]"

    def half(k: str) -> tuple[str, str]:
        return f"{m[k]['r']:+.3f}{stars(m[k]['p'])}", ""

    def tau(k: str) -> tuple[str, str]:
        r = a[k]
        return f"{r['tau']:.3f}", f"[{r['lo']:.3f}, {r['hi']:.3f}]"
    rows = [*below("Success rate", [ci("season_corr_success"), half("reliability success"), tau("success_coach_id")], []),
            *below("Success rate, coaches with 50 or more challenges", [none, half("reliability success, coaches with 50 or more challenges"), tau("success_coach_50plus")], []),
            *below("Challenge frequency", [ci("season_corr_frequency"), half("reliability frequency"), tau("frequency_coach_id")], []),
            ["Hit rate (last two minutes)", "", half("reliability catch rate")[0], ""], ["False-alarm rate (last two minutes)", "", half("reliability false-alarm rate")[0], ""],
            ["**Between measures**", "", "", ""]]
    for k, lab in (("23 success vs catch rate", "Success rate and hit rate"), ("23 success vs false-alarm rate", "Success rate and false-alarm rate"),
                   ("23 success vs frequency", "Success rate and frequency"), ("23 catch rate vs frequency", "Hit rate and frequency"),
                   ("25 success vs net value (rank)", "Success rate and net value of decisions in the last two minutes (ranks)"),
                   ("25 catch rate vs net value (rank)", "Hit rate and net value of decisions in the last two minutes (ranks)")):
        rows.append([lab, "", half(k)[0], ""])
    notes = (f"The success rate is the share of a coach's challenges that were overturned, net of season, call type and timing. Challenge frequency is the share of games with any challenge, net of season. "
             f"The hit rate and the false-alarm rate are the shares of incorrect and of correct calls in the last two minutes that the coach challenged, net of season and call type. "
             f"Season to season: the correlation of a coach's measure in consecutive seasons, weighted by the smaller count, with 95% bootstrap intervals over coaches in brackets. "
             f"Split halves: the correlation between two random halves of each coach's games, averaged over {m['splits']} splits, with stars from {m['perms']} permutations of coaches (" + STARS_NOTE.replace(" (two-sided).", "") + "). "
             f"In the lower panel, the first measure comes from one half and the second from the other. The net value is the mean value in points of a coach's decisions per opportunity, with corrected calls valued as in Section 7 and failed challenges at the cost the thresholds imply. "
             f"SD across coaches: the DerSimonian-Laird estimate for coaches' true rates, with 95% Q-profile intervals in brackets.")
    return md("Table 3. Stability of coaches' records and differences across coaches", ["Measure", "Season to season", "Split halves", "SD across coaches"], rows, notes)


def table_robust(v: dict, c20: dict, c26: dict, m: dict, power: dict | None, sc: dict) -> str:
    """Thresholds and skill across the variants (checks 2-6, 20, 26), with the power and persistence tests (checks 1, 24)."""
    rows = [["Main model (Table 4)", _sd_stars(v["main"], "d"), _sd_stars(v["main"], "c")]]
    for lab, r in v.items():
        if lab != "main" and "sd_d" in r:
            rows.append([_vlab(lab), _sd_stars(r, "d"), _sd_stars(r, "c")])
    rows.append([f"Without {c20['may_depend_with_report']} games whose report may depend on a challenge ({c20['lead_trials_dropped']} opportunities)",
                 _sd_stars(c20["model_without"], "d"), _sd_stars(c20["model_without"], "c")])
    rows.append([f"Without stand-in coaches ({c26['after_ejection']['trials']} + {c26['omicron']['trials']} opportunities)", _sd_stars(c26["without both"], "d"), _sd_stars(c26["without both"], "c")])
    thr = next((k for k in m if k.startswith("24 thresholds (sd of c ")), None)  # the key carries the estimated SD
    labs = {"24 none": "no coach differences", thr: "thresholds alone", "24 skill sd 0.25": "skill SD 0.25", "24 skill sd 0.30": "skill SD 0.30",
            "24 thresholds and skill sd 0.30": "thresholds and skill SD 0.30"}
    pers = _and([f"{_ci3(m[k], 'mean')} with {lab}" for k, lab in labs.items() if k in m])
    pw = ""
    if power:
        p0, reps = {k: f"{x['power']:.0%}" for k, x in power.items()}, next(iter(power.values()))["reps"]
        pw = (f"In {reps} simulated samples for each case, the test of no differences in skill rejects at the 5% level in " + _and([f"{p0[k]} if the true SD is {k}" for k in ("0.2", "0.3", "0.4") if k in p0]) + ". ")
    notes = ("Each row is a separate estimate of the model in Table 4, where d' is skill and c is the threshold. Stars mark statistically significant differences between coaches, from the likelihood-ratio tests of a zero SD in Table 4 (" + STARS_NOTE.replace(" (two-sided).", "") + "). "
             "The ratio in the rows on unequal variances is the SD of the evidence on incorrect calls relative to correct ones. In the row on thresholds as choices, the SD in the last column is that of the log likelihood-ratio threshold. " + pw +
             f"The last test concerns persistence. With the actual numbers of challenges per coach-season, 2,000 simulations of the model imply a season-to-season correlation of the success rate (95% range) of {pers}. "
             f"The observed correlation is {_ci3(sc)}.")
    return md("Table 5. Thresholds and skill across variants", ["Variant", "SD of coach d'", "SD of coach c"], rows, notes)


def profile_bounds(prof: list, crit: float) -> tuple[float, float]:
    """Lower and upper ends of {sd: LR(sd) <= crit} from a profile on a grid [[sd, LR], ...], linear between grid points;
    the lower end is 0 when the first grid point is inside."""
    pr = sorted((float(a), float(b)) for a, b in prof)
    inside = [i for i, (_, lr) in enumerate(pr) if lr <= crit]
    i0, i1 = inside[0], inside[-1]

    def cross(a: tuple[float, float], b: tuple[float, float]) -> float:
        return a[0] + (b[0] - a[0]) * (crit - a[1]) / (b[1] - a[1])
    lo = 0.0 if i0 == 0 else cross(pr[i0 - 1], pr[i0])
    hi = pr[i1][0] if i1 == len(pr) - 1 else cross(pr[i1], pr[i1 + 1])
    return lo, hi


FD, FL = "free disposal (a timeout is worth at least zero)", "cost floored at 0.001 points"


def table_value(c19: dict, c22: dict, c38: dict | None = None) -> str:
    """What thresholds and skill are worth (checks 19 and 22)."""
    lead, bes = c19["lead: corrected foul 2 x FT%"], c19["beside: corrected foul 2 x FT% + a possession"]
    rows = [[r["L"], f"{r['sd_value_threshold']:.3f}", f"{r['sd_value_skill']['estimate']:.3f}", f"{r['sd_value_skill']['0.25']:.3f}", f"{r['break_even_sd_skill']:.3f}",
             f"{r['gain_optimal_per_ts']:+.3f}"] for r in lead["by_cost"]]
    be = [r["break_even_sd_skill"] for r in bes["by_cost"]]
    notes = (f"The values are points per team-season in the last two minutes, from the variant of Table 5 in which thresholds are choices. The fitted thresholds imply that a failed challenge costs {lead['implied_cost_mean']:.3f} points on average. "
             "The first row uses this implied cost for each opportunity, and the other rows use one fixed cost. The value SD is the SD across coaches of the value of the same opportunities when only the threshold or only skill varies. "
             "The break-even skill SD is the one at which skill would matter as much as the thresholds do. "
             f"If a corrected foul were also worth a possession, the break-even would range from {min(be):.3f} to {max(be):.3f}. "
             f"Value of a timeout: {c22['timeout_points']:+.3f} points (95% interval {c22['timeout_points_ci'][0]:+.3f} to {c22['timeout_points_ci'][1]:+.3f}) from equation (5), "
             f"and {c22['all games, logit']['points']:+.3f} points ({c22['all games, logit']['ci'][0]:+.3f} to {c22['all games, logit']['ci'][1]:+.3f}) from a logistic regression on all {c22['all games, logit']['games']:,} games with a margin of ten points or fewer two minutes before the end.")
    return md("Table E.1. The value of thresholds and skill", ["Cost of a failed challenge (points)", "Value SD, thresholds", "Value SD, skill at its estimate",
                                                                "Value SD, skill SD 0.25", "Break-even skill SD", "Gain at optimal thresholds"], rows, notes)


def table_data_checks(c20: dict, c21: dict, c26: dict) -> str:
    """The last two minutes, the two truths and stand-in coaches (checks 20, 21, 26)."""
    rows = [["Failed" if not r["won"] else "Successful", f"{r['n']:,}", f"{r['with_row']:,}", "not comparable" if r["won"] else f"{r['agree']:.3f}"] for r in sorted(c21["lead_challenges"], key=lambda r: r["won"])]
    tab = {(h, q): n for h, q, n in c20["report_by_rule"]}
    with_report = tab.get((True, True), 0) + tab.get((True, False), 0)
    without = tab.get((False, True), 0) + tab.get((False, False), 0)
    a, o = c26["after_ejection"], c26["omicron"]
    notes = ("The table compares, for each challenge in the main sample, the replay ruling with the L2M row of the challenged play, if that row is the challenger's. After a successful challenge, the row assesses the corrected call, so it cannot be compared with the ruling. "
             f"The league publishes a report if the margin is three points or fewer at any time in the last two minutes. By our calculation, {tab.get((True, True), 0):,} of the {with_report:,} games with a report meet this rule, and {tab.get((False, True), 0)} of the {without:,} games without one does. "
             f"In {c20['may_depend_with_report']} games with a report, the game first came within three points when a team won a challenge in the last two minutes, or later. "
             f"Stand-in coaches: {a['trials']} opportunities follow the ejection of the team's head coach ({a['hit'] + a['fa']} challenged), and {o['trials']} fall in the Omicron weeks ({o['hit'] + o['fa']} challenged).")
    return md("Table A.1. Agreement between the replay ruling and the L2M assessment", ["Challenge", "Challenges", "With the challenger's L2M row", "Of these, assessment agrees with the ruling"], rows, notes)


ERA_ROWS = [("main", "Main specification"),
            ("1a without trials after a challenge earlier in the game", "Without opportunities after a challenge earlier in the game"),
            ("1b previous outcome = most recent challenge, the game included", "Previous outcome from the most recent challenge, same game included"),
            ("2 coaches seen in both eras", "Coaches seen in both eras"),
            ("3a coach x era effects", "Coach-by-era effects"),
            ("3b coach x team effects", "Coach-by-team effects"),
            ("4 games since the previous challenge (2-3, 4+)", "Indicators for games since the previous challenge")]


def table_era(c27: dict, c28: dict) -> str:
    """Table D.2: the shift on correct calls before and from 2023-24 (check 28), and with experience (check 27)."""
    rows = []
    for k, lab in ERA_ROWS:
        r = c28[k]
        rows.append([lab, est(r["pre"]["prev_fail"]["correct"], stars=True), est(r["post"]["prev_fail"]["correct"], stars=True), est(r["all"]["pf_era2"]["correct"], stars=True),
                     f"{r['pre']['n']:,}", f"{r['post']['n']:,}"])
    for k, lab in (("exp_n", "Career challenges"), ("exp_s", "Challenges earlier in the season")):
        e = c27[k]
        rows.append([f"{lab} (log), interacted with the previous failure", f"{est(e['pre log']['pf_lx']['correct'], stars=True)} (interaction)", "",
                     est(e["all era log"]["pf_era2"]["correct"], stars=True), f"{e['pre base']['n']:,}", ""])
    era = {bool(x["era2"]): x for x in c27["challenges per coach-game"]["era"]}
    notes = ("The table shows the change in the probability of challenging a correct call after a failed previous challenge, as in Table 6. Standard errors, clustered by coach, are in parentheses. " + STARS_NOTE + " "
             "The difference is the interaction of the previous failure with the seasons from 2023-24 in the pooled sample. In the last two rows, the first column shows the interaction of the previous failure with the logarithm of the coach's earlier challenges, "
             f"and the difference controls for this interaction. Coaches made {era[False]['per_coach_game']:.3f} challenges per game before 2023-24 and {era[True]['per_coach_game']:.3f} from 2023-24.")
    return md("Table D.2. The response to a failed challenge before and from 2023-24", ["Specification", "Before 2023-24", "From 2023-24", "Difference", "Opportunities before", "Opportunities from"], rows, notes)


GAP_ROWS = [("g1", "1"), ("g2", "2"), ("g3", "3"), ("g46", "4 to 6"), ("g7", "7 or more")]


def wilcoxon_sentence(p_all: float, p_pre: float) -> str:
    """The direction test with the statistic of Selten, Abbink and Cox (2005, p. 10); the wording follows the 5% level."""
    test = "in a one-sided Wilcoxon signed-rank test across coaches"
    if p_all < 0.05 <= p_pre:
        return (f"The difference is statistically significant at the 5% level {test} (p = {p_all:.3f}), which is the test used in the original paper. "
                f"It is not significant before 2023-24 (p = {p_pre:.3f}).")
    return f"The p-value {test}, which is the test used in the original paper, is {p_all:.3f} for all seasons and {p_pre:.3f} before 2023-24."


def table_gap(c: dict) -> str:
    """Table D.1: the shift after a failure by games since that challenge, with no challenge in between (check 30);
    the notes give the threshold by games since, failure and success against a reference (check 29), the full-game
    panel by era and the direction test (check 31)."""
    labs = ("all seasons", "before 2023-24")
    rows = []
    for k, lab in GAP_ROWS:
        rows.append([lab, *[est(c[f"30 trials by gap, {s}"][f"pf_{k}"]["correct"], stars=True) for s in labs], *[est(c[f"30 full-game by gap, {s}"][f"pf_{k}"], stars=True) for s in labs]])
    rows.append(["Slope in log games since", *[est(c[f"30 trials slope in log gap, {s}"]["pf_lgap"]["correct"], stars=True) for s in labs], "", ""])
    rows.append(["Opportunities or coach-games", *[f"{c[f'30 trials by gap, {s}']['n']:,}" for s in labs], *[f"{c[f'30 full-game by gap, {s}']['n']:,}" for s in labs]])

    def ci(v: list) -> str:
        return f"{v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})"
    g1, g2 = (c[f"30 rates gap 1, {s}"]["diff"] for s in labs), (c[f"30 rates gap 2+, {s}"]["diff"] for s in labs)
    (a1, p1), (a2, p2) = g1, g2
    lag = {s: c[f"29 full-game lags, {s}"][0] for s in labs}
    b0, b1 = c["30 full-game baseline, before 2023-24"]["prev_fail"], c["30 full-game baseline, from 2023-24"]["prev_fail"]
    dt = {s: c[f"31 direction test, {s}"] for s in labs}
    notes = ("Each cell is the difference between a previous failure and a previous success, by the number of games since that challenge, with no challenge in between. The first two columns are for correct calls in the last two minutes, as in Table 6. "
             "The last two are for any challenge in a game, with coach, season and week effects. Standard errors, clustered by coach, are in parentheses. " + STARS_NOTE + " "
             f"Previous failure at any distance, full game: {est(b0)} before 2023-24 and {est(b1)} from 2023-24. "
             f"Direction test, adapted from Selten, Abbink and Cox (2005): we permute outcomes within each coach's season and compare the share of games with a challenge right after a failure with its expected value. "
             f"The share is {100 * dt['all seasons']['mean_s']:.1f} pp below its expected value on average over {dt['all seasons']['coaches']} coaches (one-sided permutation p = {dt['all seasons']['perm_p']:.3f}). "
             f"Before 2023-24, it is {100 * dt['before 2023-24']['mean_s']:.1f} pp below for {dt['before 2023-24']['coaches']} coaches (p = {dt['before 2023-24']['perm_p']:.3f}). "
             f"{wilcoxon_sentence(dt['all seasons']['wilcoxon_p'], dt['before 2023-24']['wilcoxon_p'])}")
    return md("Table D.1. The shift after a failure by games since that challenge", ["Games since the failure", "Last two minutes, all seasons", "Last two minutes, before 2023-24",
              "Full game, all seasons", "Full game, before 2023-24"], rows, notes)


def _pp(e: list | tuple) -> str:
    """A linear-probability estimate and its standard error in percentage points: '-4.9 pp (1.3)'."""
    return f"{100 * e[0]:+.1f} pp ({100 * e[1]:.1f})"


def _ci(v: list | tuple, d: int = 3) -> str:
    """An estimate with its 95% interval from [estimate, low, high]."""
    return f"{v[0]:+.{d}f} ({v[1]:+.{d}f} to {v[2]:+.{d}f})"


def _cr(r: dict) -> str:
    """A correlation with its 95% interval, two decimals."""
    return f"{r['corr']:+.2f} ({r['lo']:+.2f} to {r['hi']:+.2f})"


CHECK_HEADERS = ["Check", "Estimate", "Comparison or note"]


def table_record_checks(m: dict, a: dict) -> str:
    """Table B.2: split-half reliability of the success and catch rates (check 23) and the out-of-sample fit of
    season, team and coach effects (accuracy, two-way)."""
    n = m["perms"]
    big = m["reliability success, coaches with 50 or more challenges"]
    rows = [["Split-half correlation of the success rate, all coaches", _rp(m["reliability success"], n), ""],
            ["Split-half correlation of the success rate, coaches with 50 or more challenges", _rp(big, n), f"{big['coaches']:.0f} coaches"],
            ["Split-half correlation of the hit rate", _rp(m["reliability catch rate"], n), ""],
            ["Success rate over all challenges and the threshold in the last two minutes (empirical Bayes), correlation", f"{m['23 success vs EB threshold (full sample)']:+.3f}",
             "shares sampling noise: the challenges in the last two minutes enter both"]]
    for lab, k in (("success rate", "season_corr_success"), ("challenge frequency", "season_corr_frequency")):
        r = a.get(k, {})
        if "corr_raw" in r:
            rows += [[f"Season-to-season correlation of the {lab}, raw rate", f"{r['corr_raw']:+.3f}", f"{r['pairs']} pairs"],
                     [f"Season-to-season correlation of the {lab}, net of season means only", f"{r['corr_season']:+.3f}", "Table 3 also nets out call type and timing" if lab == "success rate" else "as in Table 3"]]
    for lab, k, base in (("the success rate", "two_way_success", "season, call type and late effects"), ("challenge frequency", "two_way_any", "season effects")):
        r = a[k]
        rows += [[f"Out-of-sample R-squared of {lab}, {base} only", f"{r['oos_season']:.3f}", ""],
                 [f"Out-of-sample R-squared of {lab}, season and team effects", f"{r['oos_team']:.3f}", ""],
                 [f"Out-of-sample R-squared of {lab}, season and coach effects", f"{r['oos_coach']:.3f}", ""]]
    notes = (f"Split halves are as in Table 3, with p-values from {n} permutations of coaches. The threshold is the coach's empirical-Bayes threshold from the model of Table 4. "
             "The out-of-sample R-squared is the share of the variance explained in games not used in the estimation (alternate games of each coach-team-season). It refers to the success of a challenge or to any challenge in a team-game. "
             "The success regressions also include the call type and an indicator for the last two minutes.")
    return md("Table B.2. Further checks of the challenger's record", CHECK_HEADERS, rows, notes)


def table_threshold_checks(c1: dict, v: dict, power: dict, c39: dict, val: dict, c19: dict, mf: dict) -> str:
    """Table C.2: the SDs and their profile, power, the model extensions against the main model, coach against team,
    the split-half and model-free tests, coaching quality and the value of skill (checks 1-8, 33, 37, 39, 7, 19)."""
    lead, main_k = c1["lead"], len(v["main"]["th"])
    prof = sorted((float(s), float(lr)) for s, lr in lead["profile_sd_d"])
    i0 = max(i for i, (_, lr) in enumerate(prof) if lr <= 2.706)  # grid points around the one-sided and two-sided 95% bounds of Table 4
    i1 = min(i for i, (_, lr) in enumerate(prof) if lr > 3.841)
    grid = "; ".join(f"{lr:.2f} at {_g(s)}" for s, lr in prof[i0:i1 + 1])
    pw = "; ".join(f"{round(p['power'] * p['reps'])} of {p['reps']} at correlation {p['rho']:+.1f}" for p in power.values() if p["rho"] != 0)
    sd_pw = next(p["sd_d"] for p in power.values() if p["rho"] != 0)

    def lr(k: str, r: dict | None = None) -> str:
        r = r or v[k]
        df_ = r.get("df_vs_main", len(r["th"]) - main_k)
        return f"LR {r['lr_vs_main']:.1f} ({df_} df)"
    s39 = c39["season on d"]
    t33 = v["33 timeouts held"]
    sh, nul, imp = v["8 split-half covariances"], v["8 null (coach labels permuted within season, 200 draws)"], v["8 model-implied (50 simulations each)"]
    rows = [["SD of threshold c", f"{lead['sd_c']:.3f}", f"LR {lead['lr_sd_c']:.2f}"], ["SD of skill d'", f"{lead['sd_d']:.3f}", f"LR {lead['lr_sd_d']:.2f}"],
            ["Profile LR of the SD of skill", grid, "grid points around the 95% bounds of Table 4"],
            [f"Power of the test of no skill differences at a skill SD of {sd_pw:.1f}", pw, "samples in which the test rejects"],
            ["Subtype item effects on d' and c", lr("2 subtype item effects on d' and c"), ""],
            ["Season effects on d' as well as c", lr("", s39), f"SD of c {s39['sd_c']:.3f}, SD of d' {s39['sd_d']:.3f}"],
            ["Situation shifters on c (margin, minutes and timeouts left)", lr("6 situation shifters on c (margin, minutes left, timeouts held)"), ""],
            ["Difficulty label of the call on d' and c", lr("2 difficulty label on d' and c"), f"{v['2 difficulty labels']['other']} calls are not labeled observable. {v['2 difficulty labels']['missing']} calls without a label count as observable"],
            ["Shift of c per timeout held, skill not shifted", f"{t33['c_shift_per_timeout']:+.3f}", f"LR {t33['lr_1df']:.2f} (1 df)"],
            ["Grouping by team instead of coach", f"change in log likelihood {v['5 grouping by team instead of coach']['loglik_minus_main']:+.2f}", "same number of parameters"],
            ["Grouping by coach-team spell", f"change in log likelihood {v['5 grouping by coach-team spell']['loglik_minus_main']:+.2f}", "same number of parameters"],
            ["Team shifts of c", lr("5 team shifts on c only"), ""],
            ["Split-half covariance, hit rate in one half with false-alarm rate in the other", f"{sh['cov_hit_fa']:+.5f}",
             f"thresholds alone {imp['thresholds only']['cov_hit_fa']:+.4f}; skill SD 0.3 {imp['skill sd 0.3']['cov_hit_fa']:+.4f}; "
             f"null 95% {nul['cov_hit_fa'].get('q025', nul['cov_hit_fa']['q05']):+.4f} to {nul['cov_hit_fa'].get('q975', nul['cov_hit_fa']['q95']):+.4f}"],
            ["Split-half covariance of false-alarm rates", f"p {_p(nul['cov_fa']['p_ge'])}", "against the null"],
            ["Slope of the miss share on the challenge rate across coaches (split halves)", _ci([mf["slope"], mf["lo"], mf["hi"]]),
             f"thresholds alone {mf['bench']['B']['mean']:+.3f}; skill SD 0.3 {mf['bench']['C']['mean']:+.3f}"]]
    pv, sv = val["previous-season ratings (lead)"], val["same-season ratings"]
    rows += [["SD of coaching quality, previous-season ratings", f"{pv['sd_quality']:.1f} points per game", ""]]
    for lab, r in (("previous-season", pv), ("same-season", sv)):
        rows += [[f"Coaching quality and the threshold (empirical Bayes), {lab} ratings", _cr(r["correlations"]["c_eb"]), "not separate evidence on skill (notes)"],
                 [f"Coaching quality and challenge frequency, {lab} ratings", _cr(r["correlations"]["frequency"]), ""]]
    imp_row = next(r for r in c19["lead: corrected foul 2 x FT%"]["by_cost"] if r["L"] == "implied")
    rows.append(["SD across coaches of the value of the same opportunities, skill SD at its estimate", f"{imp_row['sd_value_skill']['estimate']:.3f} points per team-season",
                 "at the cost implied by the mean fitted log threshold (Table E.1)"])
    notes = ("LR is the likelihood-ratio statistic, against the main model of Table 4 where degrees of freedom are shown. The profile LR fixes the SD of skill at each value. "
             "Power is the share of simulated samples in which the test of no differences in skill rejects at the 5% level, for the skill SD and the correlation with the threshold shown. "
             "The split-half covariances are across coaches, between random halves of each coach's opportunities, net of season and call type. They are compared with simulations of the model and with the 95% range under permuted coach labels. "
             "Coaching quality is the team's point differential net of roster strength, from player ratings. "
             "The fitted correlation of the coach effects on d' and c is at its boundary of one, so the empirical-Bayes estimates of skill and threshold correlate equally with any other measure.")
    return md("Table C.2. Further checks of thresholds and skill", CHECK_HEADERS, rows, notes)


def _g(s: float) -> str:
    """A grid value with two decimals, or three when needed (0.20, 0.25, 0.275)."""
    return f"{s:.2f}" if round(s, 2) == round(s, 3) else f"{s:.3f}"


def table_failure_checks(c36: dict, c: dict, c2: dict, c26: dict, c28: dict, c27: dict, ap: dict, c32: dict) -> str:
    """Table D.4: further checks of the response to a failed challenge (checks 9-17, 26-30, 33, 36, the appendix
    models) and of the response to a published miss in the previous game (check 32)."""
    sh, pl_ = c36["by era"]["shifts"], c36["by era with the placebo"]["shifts"]
    rows = [["**The response to a failed challenge**", "", ""]]
    for lab, k in (("before 2023-24", "early"), ("from 2023-24", "late")):
        s = sh[f"c:prev_fail_{k}"]
        rows.append([f"Shift of c after a failure, hierarchical model, {lab}", f"{s['est']:+.3f} ({s['se']:.3f}; p {_p(s['p'])})", f"placebo {pl_[f'c:lead_fail_{k}']['est']:+.3f}"])
    rows += [["Unadjusted c, failure minus success, one game since", _ci(c["30 rates gap 1, all seasons"]["diff"]["c"]), ""],
             ["Unadjusted c, failure minus success, two or more games since", _ci(c["30 rates gap 2+, all seasons"]["diff"]["c"]), ""]]
    fg = c["30 full-game by gap, all seasons"]
    rows += [[f"Full game, {lab} games since the failure", _pp(fg[f"pf_{k}"]), ""] for k, lab in GAP_ROWS if k != "g1"]
    rows.append(["Last two minutes, slope on correct calls in log games since", est(c["30 trials slope in log gap, all seasons"]["pf_lgap"]["correct"]), ""])
    rows += [["Opponent failed earlier in the same game", _pp(c2["10 opponent failed or won earlier in this game"]["opp_fail_now"]["correct"]), ""],
             ["Full game, own previous failure minus the opponent's", _pp(c2["10 full-game opponent (both challenged)"]["test_0"]), ""]]
    p_h = [_p(c2["11 home games"]["at_home"][k][2]) for k in ("incorrect", "correct")]
    b_h = [c2["11 home games"]["at_home"][k][0] for k in ("incorrect", "correct")]
    home = f"home minus away: {100 * b_h[0]:+.1f} pp on incorrect calls (p {p_h[0]}), {100 * b_h[1]:+.1f} pp on correct calls (p {p_h[1]})"
    for lab, k in (("Margin and seconds left controlled", "11 margin (clipped, squared, ahead) and seconds left"), ("Opportunities with a margin of three points or fewer", "11 |margin| <= 3"),
                   ("Home games as a control", "11 home games"), ("Two timeouts left as a control, all seasons", "33 two timeouts held as a control"),
                   ("Two timeouts left as a control, before 2023-24", "33 two timeouts held as a control, before 2023-24"),
                   ("Challenge held, no condition on timeouts", "beside: challenge held (17/fixed choice 2)"), ("Misses assessed Observable only", "16 misses graded Observable only")):
        rows.append([lab, _pp(c2[k]["prev_fail"]["correct"]), home if k == "11 home games" else ""])
    rows += [["Without opportunities after a head coach's ejection and in the COVID-19 weeks", _pp(c26["claim 2 without both"]["prev_fail"]["correct"]), ""]]
    for lab, e in (("previous outcome from the most recent challenge, same game included", c28["1b previous outcome = most recent challenge, the game included"]["all"]["pf_era2"]["correct"]),
                   ("coaches seen in both eras", c28["2 coaches seen in both eras"]["all"]["pf_era2"]["correct"]),
                   ("challenges earlier in the season controlled", c27["exp_s"]["all era log"]["pf_era2"]["correct"])):
        rows.append([f"Difference from 2023-24 minus before, {lab}", f"{100 * e[0]:+.1f} pp (p {_p(e[2])})", ""])
    era = {bool(r["era2"]): r["per_coach_game"] for r in c27["challenges per coach-game"]["era"]}
    rows.append(["Challenges per coach-game", f"{era[False]:.3f} before 2023-24; {era[True]:.3f} from 2023-24", ""])
    rc = {s: {r["prev"]: r["c"] for r in c2[f"rates by previous outcome, {s}"]["table"]} for s in ("before 2023-24", "from 2023-24")}
    rows.append(["Unadjusted c after a failure", f"{rc['before 2023-24']['fail']:.2f} before 2023-24; {rc['from 2023-24']['fail']:.2f} from 2023-24",
                 f"after a success {rc['before 2023-24']['success']:.2f} and {rc['from 2023-24']['success']:.2f}"])
    rl = ap["review_labels"]["all"]
    rows += [["Any challenge after a failure, by review label (Ruling Stands / Support Ruling)", f"{rl['stands'][0]:+.3f} / {rl['support'][0]:+.3f}", ""],
             ["Before 2023-24, failure x log challenges earlier in the season", est(c27["exp_s"]["pre log"]["pf_lx"]["correct"]), ""]]
    for lab in ("all seasons", "before 2023-24"):
        g = c[f"29 full-game lags, {lab}"][0]
        rows.append([f"Full game, against no challenge one game back, {lab}", f"failure {_pp(g['fail'])}; success {_pp(g['succ'])}", ""])
    a32 = c32["full game, lead, all seasons"]
    rows += [["**A published miss in the previous game**", "", ""],
             ["Coach-games whose previous game has an L2M report", f"{a32['base']['n']:,}",
              f"{a32['share with a miss']:.1%} follow an unchallenged incorrect call against the team with a challenge and a timeout held"]]
    for lab, k in (("all seasons", "all seasons"), ("before 2023-24", "before 2023-24"), ("from 2023-24", "from 2023-24")):
        rows.append([f"Any challenge after such a game, {lab}", est(c32[f"full game, lead, {k}"]["base"]["prev_miss"]), ""])
    rows += [["Any challenge, the previous game's challenge outcome controlled", est(a32["with previous outcome"]["prev_miss"]), ""],
             ["Placebo: a miss in the next game", est(a32["placebo"]["next_miss"]), ""],
             ["Last two minutes, challenges of correct calls", est(c32["window, all seasons"]["prev_miss"]["correct"]), ""],
             ["Last two minutes, threshold c (95% interval)", _ci(c32["window rates, all seasons"]["diff"]["c"], 2), ""]]
    notes = ("The table compares a previous failure with a previous success unless a row states otherwise. Standard errors are in parentheses, clustered by coach in the linear probability rows. Cells in pp are percentage points of the chance of a challenge. "
             "The rows for the last two minutes are for correct calls, as in Table 6, and the full-game rows are for any challenge in a game, as in Table D.1. The hierarchical rows and their placebo repeat the lower panel of Table 6. "
             "Unadjusted c is the threshold implied by the hit and false-alarm rates of all coaches together, with 95% bootstrap intervals. "
             "A published miss is an incorrect call that the coach left unchallenged and that the L2M report of the previous game lists.")
    return md("Table D.4. Further checks of the response to a failed challenge", CHECK_HEADERS, rows, notes)


def table_error_checks(c3: dict, c40: dict, c2: dict, up: dict, c22: dict | None = None, c38: dict | None = None) -> str:
    """Table E.3: the expected-value benchmark with the challenge budget (checks 22 and 38), impulse balance (check 40),
    unchallenged errors by condition (check 18), the misses after a failure (check 14) and the partial 2026-27 season
    (update)."""
    k18 = c3["18 conditions, wrong x kind"]
    rows = []
    if c22 is not None and "budget" in c22:
        bu = c22["budget"]
        rows += [["**Benchmark with the challenge budget**", "", ""],
                 ["Observed miss share", f"{100 * c22['observed_miss_share']:.1f}%", ""],
                 ["Optimal miss share, timeout at its estimate", f"{100 * bu['optimal_miss_share estimate']['miss_share']:.1f}%", f"T = {bu['T_estimate']:.3f} points"],
                 ["Optimal miss share, timeout at the interval's upper end", f"{100 * bu['optimal_miss_share ci high']['miss_share']:.1f}%", f"T = {bu['T_ci'][1]:.3f} points"],
                 ["Timeout value at which the optimal share equals the observed one", f"{bu['T_matching_observed']:.3f} points", ""],
                 ["Static benchmark: each opportunity on its own, timeout plus the option value", f"{100 * c22['optimal_miss_share_external (timeout + option value)']['miss_share']:.1f}%",
                  f"cost {c22['optimal_miss_share_external (timeout + option value)']['L']:.3f} points"]]
        cp, fq = bu.get("common population"), bu.get("fourth quarter")
        if cp:
            rows += [["Incorrect calls not corrected, common population: observed / optimal", f"{100 * cp['observed']:.1f}% / {100 * cp['optimal']:.1f}%",
                      f"{cp['incorrect']} incorrect calls"],
                     ["Miss share, fourth quarter only: observed / optimal", f"{100 * fq['observed']:.1f}% / {100 * fq['optimal']:.1f}%", f"{fq['incorrect']} incorrect calls"]]
        if c38 is not None:
            r = c38[FD]
            rows += [["Observed minus optimal (95%), with the budget", f"{100 * r['gap'][1]:.1f} pp ({100 * r['gap'][0]:.1f} to {100 * r['gap'][2]:.1f})",
                      f"observed above optimal in {r['share_gap_positive']:.1%} of {c38['reps']:,} draws"]]
        for key, lam in (("lam 2", "losses weighted 2"), ("lam 2, timeout only", "only the timeout weighted 2"), ("lam 1", "losses weighted 1")):
            if key not in c40:
                continue
            r = c40[key]
            rows += [[f"Impulse balance, {lam}: miss share, timeout at its estimate", f"{100 * r['external']['miss_share']:.1f}%",
                      f"draws {100 * r['external draws']['miss_share'][0]:.1f}% to {100 * r['external draws']['miss_share'][2]:.1f}%"],
                     [f"Impulse balance, {lam}: miss share, timeout at the matching value", f"{100 * r['implied']['miss_share']:.1f}%", ""]]
        r2 = c40["lam 2"]
        rows += [["Timeout value balancing the impulses at the fitted thresholds (losses weighted 2)", f"{r2['L_to_balance_at_fitted']:.3f} points", ""],
                 ["Share of misses noticed that balances the impulses, timeout at its estimate", f"{r2['external']['perceived_share_to_balance']:.3f}", ""]]
    rows += [[f"Challenging incorrect calls: {lab}", _pp(k18[k]["incorrect"]), ""] for k, lab in (("pen_foul", "a foul by a team in the penalty"), ("busy2", "two or more events in the 10 seconds before"),
                                                                                                    ("last30", "last 30 seconds"), ("behind", "trailing"))]
    ext, imp = c40["within coach, cost external"], c40["within coach, cost implied"]

    def b(r: dict) -> str:
        return f"{r['est']:+.3f} ({r['se']:.3f}; p {_p(r['p'])})"
    rows += [["Threshold on the previous season's impulse imbalance, timeout at its estimate", b(ext["imbalance"]), ""],
             ["Threshold on the previous season's impulse imbalance, timeout at the matching value", b(imp["imbalance"]), ""],
             ["Threshold on the previous season's share of incorrect calls", b(ext["incorrect share"]), ""],
             ["Impulse-balance sample", f"{ext['trials']:,} opportunities", f"{ext['coach_seasons']} coach-seasons of {ext['coaches']} coaches"]]
    cst = c2["14 cost"]
    rows += [["Extra unchallenged incorrect calls per post-failure team-game (95%)", f"{cst['extra_misses']:.3f} ({cst['extra_misses_ci'][1]:.3f} to {cst['extra_misses_ci'][0]:.3f})",
              "the miss side is not identified"],
             ["Post-failure team-games in the last two minutes per team-season", f"{cst['per_team_season_games']:.1f}", ""],
             ["Points per team-season from the extra misses", f"{cst['points_per_team_season']:.3f}", ""]]
    m = up["model"]
    rows += [["**With the 2026-27 season to 28 November 2026**", "", ""], ["Opportunities added", f"{up['counts_2026_27']['trials']:,}", ""],
             ["Incorrect calls missed", f"{100 * up['counts']['miss_share']:.1f}%", ""], ["SD of skill d' / SD of threshold c", f"{m['sd_d']:.3f} / {m['sd_c']:.3f}", ""]]
    notes = ("The benchmark is the policy in Appendix E, with a timeout valued as in Section 7. The miss share is the share of incorrect calls left unchallenged while the coach still holds a challenge. "
             "The common population is every incorrect call of the team-games that start the last two minutes with a challenge, and it counts a call met after the challenges are spent as uncorrected. "
             "The draws vary the value of a timeout, skill and the observed share for the gap, and the value of a timeout for impulse balance. The matching value is the timeout value at which the optimal share equals the observed one. "
             "The rows on challenging incorrect calls show the change in the probability of a challenge under each condition, with standard errors clustered by coach. "
             "The rows on the threshold regress it on the coach's standardized imbalance of impulses in the previous season, inside the model of Table 4. "
             "Extra unchallenged incorrect calls are those after a failure minus those after a success, valued as in Table E.2.")
    return md("Table E.3. Further checks of unchallenged errors and the 2026-27 season", CHECK_HEADERS, rows, notes)


def season_pairs(d: pl.DataFrame) -> pl.DataFrame:
    """A coach's mean residual (y - p) in consecutive seasons, with the smaller count (as accuracy.season_corr)."""
    a = (d.group_by("coach_id", "season").agg((pl.col("y") - pl.col("p")).mean().alias("r"), pl.len().alias("n")).sort("coach_id", "season")
         .with_columns(pl.col("r").shift(1).over("coach_id").alias("r_prev"), pl.col("season").shift(1).over("coach_id").alias("s_prev"),
                       pl.col("n").shift(1).over("coach_id").alias("n_prev")))
    return (a.filter(pl.col("r_prev").is_not_null() & (pl.col("season").str.slice(0, 4).cast(pl.Int64) - pl.col("s_prev").str.slice(0, 4).cast(pl.Int64) == 1))
            .with_columns(pl.min_horizontal("n", "n_prev").alias("w")))


def figure_persistence(ch: pl.DataFrame, tg: pl.DataFrame, a: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from nbachallenge import accuracy as acc
    from nbachallenge import data as d

    panels = (("Challenge frequency (any challenge in a game)", acc.frequency_sample(ch, tg, d.MAIN_SEASONS), a["season_corr_frequency"]),
              ("Success rate (challenge overturned the call)", acc.challenge_sample(ch, tg, d.MAIN_SEASONS), a["season_corr_success"]))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (title, df, sc) in zip(axes, panels, strict=True):
        p = season_pairs(df)
        ax.scatter(p["r_prev"], p["r"], s=p["w"] / p["w"].max() * 26 + 3, alpha=0.45, color="#3b6ea8", linewidths=0)
        ax.axhline(0, color="grey", lw=0.5)
        ax.axvline(0, color="grey", lw=0.5)
        ax.set_title(f"{title}\ncorrelation {sc['corr']:+.2f} ({sc['lo']:+.2f} to {sc['hi']:+.2f})", fontsize=9)
        ax.set_xlabel("Coach's season, deviation from the league")
        ax.set_ylabel("Same coach, next season")
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


def _save(fig, path: Path) -> None:
    """The PNG and a vector PDF, with the author in the metadata and no date."""
    import matplotlib as mpl

    mpl.rcParams["pdf.fonttype"] = 42  # TrueType fonts embedded whole, as journals ask
    fig.savefig(path, dpi=200, metadata={"Author": "Zhi Li"})
    fig.savefig(path.with_suffix(".pdf"), metadata={"Author": "Zhi Li", "CreationDate": None})


DIAMETER = 0.088  # points per opportunity in Figure 2; the diameter, not the area, so that 27 and 227 look different
FEW, MANY = 5, 10  # incorrect calls: coaches with fewer than FEW are not drawn, those with MANY or more are filled


def coach_rates(trials: pl.DataFrame) -> pl.DataFrame:
    """Each coach's share of incorrect calls challenged (hit) and of correct calls challenged (fa), net of the average for
    the same season, call kind and truth; coaches with at least FEW incorrect calls."""
    r = trials.with_columns(pl.col("challenged").cast(pl.Float64).alias("y"))
    r = r.with_columns((pl.col("y") - pl.col("y").mean().over("season", "kind", "signal")).alias("r"))
    out = r.group_by("coach_id").agg(pl.col("r").filter(pl.col("signal")).mean().alias("hit"), pl.col("r").filter(~pl.col("signal")).mean().alias("fa"),
                                     pl.col("signal").sum().alias("n_incorrect"), pl.len().alias("n"))
    return out.filter(pl.col("n_incorrect") >= FEW).drop_nulls().sort("coach_id")


def figure_coaches(rates: pl.DataFrame, path: Path) -> None:
    """Coaches by the shares of correct and of incorrect calls they challenge, in four quadrants. No
    names: one coach's position is too uncertain."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xl, yl = 13.5, 42.0
    if 100 * rates["fa"].abs().max() > xl or 100 * rates["hit"].abs().max() > yl:
        raise ValueError("a coach lies outside the axes of Figure 2")
    fig, ax = plt.subplots(figsize=(5.8, 4.9))
    ax.axhline(0, color="#888888", lw=0.8)
    ax.axvline(0, color="#888888", lw=0.8)
    # diameter proportional to the opportunities, the largest drawn first so that small points stay visible
    for q in rates.sort("n", "coach_id", descending=[True, False]).iter_rows(named=True):
        many = q["n_incorrect"] >= MANY
        ax.scatter(100 * q["fa"], 100 * q["hit"], s=(DIAMETER * q["n"]) ** 2, zorder=3, facecolor="#7f9fc6" if many else "white", edgecolor="#24507f", lw=0.9, alpha=0.85)
    for a, b, ha, va, lab in ((xl, yl, "right", "top", "Lower threshold\n(less cautious)"), (-xl, -yl, "left", "bottom", "Higher threshold\n(more cautious)"),
                              (-xl, yl, "left", "top", "More skill"), (xl, -yl, "right", "bottom", "Less skill")):
        ax.text(0.97 * a, 0.97 * b, lab, ha=ha, va=va, fontsize=9, color="#333333")
    ax.set_xlim(-xl, xl)
    ax.set_ylim(-yl, yl)
    ax.set_xlabel("Correct calls challenged,\ndifference from the average (percentage points)")
    ax.set_ylabel("Incorrect calls challenged,\ndifference from the average (percentage points)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    def key(area: float, face: str, edge: str = "#24507f") -> object:
        return ax.scatter([], [], s=area, facecolor=face, edgecolor=edge, lw=0.9)
    fig.legend([key(60, "white"), key(60, "#7f9fc6")], [f"{FEW} to {MANY - 1} incorrect calls", f"{MANY} or more"], fontsize=8, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 0.065))
    fig.legend([key((DIAMETER * k) ** 2, "#d0d0d0", "#d0d0d0") for k in (50, 100, 200)], ["50 opportunities", "100", "200"], fontsize=8, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 0.012))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    _save(fig, path)
    plt.close(fig)


def figure_lags(c: dict, path: Path) -> None:
    """The window shift on correct calls after a failure, by games since that challenge with no challenge in between
    (Table D.1's columns for the last two minutes), in percentage points."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for j, (s_, col, lab) in enumerate((("all seasons", "#3b6ea8", "All seasons"), ("before 2023-24", "#c0504d", "Before 2023-24"))):
        r = c[f"30 trials by gap, {s_}"]
        x = [i + 1 + (j - 0.5) * 0.15 for i in range(len(GAP_ROWS))]
        y = [100 * r[f"pf_{k}"]["correct"][0] for k, _ in GAP_ROWS]
        e = [196 * r[f"pf_{k}"]["correct"][1] for k, _ in GAP_ROWS]
        ax.errorbar(x, y, yerr=e, fmt="o", color=col, capsize=3, label=lab)
    ax.set_xticks(range(1, len(GAP_ROWS) + 1), [g for _, g in GAP_ROWS])
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_xlabel("Games since the failed challenge")
    ax.set_ylabel("Challenges of correct calls, after failure\nminus after success (percentage points)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


def same_direction(rates: pl.DataFrame) -> tuple[int, int, int, int]:
    """Coaches in the two threshold quadrants of Figure 2 (both shares above or both below the average) and coaches
    shown; the same two counts among coaches with MANY or more incorrect calls."""
    many = rates.filter(pl.col("n_incorrect") >= MANY)
    along, along_many = (r.filter(pl.col("hit") * pl.col("fa") > 0).height for r in (rates, many))
    return along, rates.height, along_many, many.height


def figure_block() -> str:
    """Figure captions, each followed by its image (relative to the exhibits file)."""
    figs = [
        ("figure1_persistence", "A coach's challenge frequency and success rate in consecutive seasons. The size of a point shows the smaller number of games (left) or challenges (right) of the two seasons."),
        ("figure2_coaches", "Coaches by the calls they challenge. Each point is a coach, and its diameter is proportional to the coach's number of opportunities. The axes are the shares of correct and of incorrect calls the coach "
         f"challenged, each minus the average for the same seasons and call types. Coaches with fewer than {FEW} incorrect calls are not shown, because one call changes their share by {100 // (FEW - 1)} pp or more. All estimates include them."),
        ("figure3_lags", "Challenges of correct calls in the last two minutes after a failed and after a successful previous challenge. Each point is the difference in the share challenged (failure minus success), "
         "in percentage points, with its 95% interval. The horizontal axis is the number of games since that challenge, with no challenge in the games between (Table D.1)."),
    ]
    return "\n\n".join(f"**Figure {n}.** {cap}\n\n![Figure {n}](fig/{f}.png)" for n, (f, cap) in enumerate(figs, 1))


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit(__doc__)
    base = Path(argv[0]) / "pipeline"
    res = base / "results"
    dest = Path(argv[1])
    (dest / "fig").mkdir(parents=True, exist_ok=True)

    def load(name: str) -> dict:
        return json.loads((res / f"{name}.json").read_text())
    power_files = sorted(res.glob("power_*.json"))
    power = json.loads(power_files[-1].read_text()) if power_files else None
    c1, v, a, c2, c3, up = load("claim1"), load("variants"), load("accuracy"), load("claim2"), load("claim3"), load("update")
    c19, c20, c21, c22, c26, m = load("check19"), load("check20"), load("check21"), load("check22"), load("check26"), load("checks23_25")
    ch = pl.read_parquet(base / "challenges.parquet")
    tg = pl.read_parquet(base / "team_games.parquet")
    opt = {k: load(k) if (res / f"{k}.json").exists() else None for k in ("check36", "check37", "check38", "check39")}
    if opt["check39"]:
        v = {**v, "2 season effects on d' as well as c": opt["check39"]["season on d"]}
    rates = coach_rates(op.sample(pl.read_parquet(base / "trials.parquet"), d.MAIN_SEASONS, timeout=True))
    c27, c28, c29, ap = load("check27"), load("check28"), load("checks29_31"), load("appendix")
    parts = [table_challenges(ch), table_trials(c3), table_record(a, m), table_model(c1), table_robust(v, c20, c26, m, power, a["season_corr_success"]), table_rejection(c2, opt["check36"]),
             figure_block(),
             "## Appendix A. Data and the Last Two Minute reports", table_data_checks(c20, c21, c26),
             "## Appendix B. The challenger's record", table_accuracy(a), table_record_checks(m, a),
             "## Appendix C. Thresholds and skill", table_variants(v, opt["check37"]),
             table_threshold_checks(c1, v, power, load("check39"), load("validation"), c19, a["model_free"]),
             "## Appendix D. The response to a failed challenge", table_gap(c29), table_era(c27, c28), table_appendix(ap, load("check41")),
             table_failure_checks(load("check36"), c29, c2, c26, c28, c27, ap, load("check32")),
             "## Appendix E. Costs, values and the 2026-27 season", table_value(c19, c22), table_cost_update(c2, up, power),
             table_error_checks(c3, load("check40"), c2, up, c22, opt["check38"])]
    figure_persistence(ch, tg, a, dest / "fig" / "figure1_persistence.png")
    figure_coaches(rates, dest / "fig" / "figure2_coaches.png")
    figure_lags(c29, dest / "fig" / "figure3_lags.png")
    (dest / "exhibits.md").write_text("# Exhibits: nba-coach-challenge (generated by nbachallenge.exhibits; do not edit)\n\n" + "\n\n".join(parts) + "\n", encoding="utf-8")
    print("Figure 2: {} of {} coaches in the two threshold quadrants, {} of {} with {} or more incorrect calls".format(*same_direction(rates), MANY))
    print(f"wrote {dest / 'exhibits.md'} and {dest / 'fig'}")


if __name__ == "__main__":
    main(sys.argv[1:])
