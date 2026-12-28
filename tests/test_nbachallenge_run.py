"""Tests for nbachallenge.run's samples, counts and result files."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from nbachallenge import run


def trials() -> pl.DataFrame:
    return pl.DataFrame({"coach_id": [1, 1, 2, 2, None], "season": ["2021-22", "2021-22", "2026-27", "2025-26", "2021-22"],
                         "ch_left": [True, True, True, False, True], "to_left": [1, 0, 2, 2, 1], "kind": ["foul", "oob", "foul", "foul", "foul"], "kind_l2m": [None] * 5,
                         "signal": [True, False, True, False, False], "challenged": [False, True, True, False, False], "game_id": ["a", "a", "b", "c", "d"]})


def test_lead_and_beside_samples() -> None:
    tr = trials()
    assert run.lead(tr).height == 1 and run.beside(tr).height == 2


def test_counts() -> None:
    c = run.counts(trials())
    assert (c["hit"], c["miss"], c["fa"], c["cr"]) == (1, 1, 1, 2) and c["miss_share"] == 0.5 and c["games"] == 4


def test_results_are_written_as_json(tmp_path: Path) -> None:
    run.save(tmp_path, "x", {"a": np.float64(1.5), "b": (1, np.int64(2)), "c": pl.DataFrame({"k": [1]}), "d": np.array([1.0])})
    assert json.loads((tmp_path / "x.json").read_text()) == {"a": 1.5, "b": [1, 2], "c": [{"k": 1}], "d": [1.0]}


def test_response_columns_split_the_previous_and_next_failure_by_era() -> None:
    t = pl.DataFrame({"season": ["2022-23", "2023-24"], "prev_fail": [1, 1], "lead_fail": [0, 1]})
    r = run.response_columns(t)
    assert r.select("prev_fail_early", "prev_fail_late", "lead_fail_early", "lead_fail_late").rows() == [(1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 1.0)]


def test_miss_share_boot_resamples_coaches() -> None:
    import numpy as np
    t = pl.DataFrame({"coach_id": [1, 1, 2, 2], "signal": [True, True, True, False], "challenged": [True, False, False, True]})
    draws = run.miss_share_boot(t, 200, np.random.default_rng(1))
    assert set(np.round(draws, 6)) <= {0.5, 1.0, round(2 / 3, 6), round(1 / 3, 6)} and len(draws) == 200
    one = pl.DataFrame({"coach_id": [1, 2], "signal": [True, True], "challenged": [False, False]})
    assert set(run.miss_share_boot(one, 20, np.random.default_rng(2))) == {1.0}


def test_balance_by_previous_outcome() -> None:
    t = pl.DataFrame({"prev_fail": [1, 1, 0, 0], "signal": [True, False, False, False], "margin": [1, 3, -2, 0],
                      "clock_sec": [30.0, 90.0, 60.0, 120.0], "kind": ["foul", "oob", "foul", "foul"], "to_left": [1, 2, 2, 2]})
    r = {row["prev"]: row for row in run.balance(t).to_dicts()}
    assert r["fail"]["n"] == 2 and r["fail"]["incorrect"] == 0.5 and r["fail"]["oob"] == 0.5 and r["fail"]["abs_margin"] == 2.0
    assert r["success"]["incorrect"] == 0.0 and r["success"]["seconds_left"] == 90.0 and r["success"]["two_timeouts"] == 1.0


def test_failed_challenge_cost_with_and_without_free_disposal() -> None:
    import numpy as np
    b = np.array([-0.02, 0.0, 0.01])
    free = run.failure_cost(b, win_slope=0.1, option=0.05, free_disposal=True)
    raw = run.failure_cost(b, win_slope=0.1, option=0.05, free_disposal=False)
    assert np.allclose(free, [0.05, 0.05, 0.15]) and np.allclose(raw, [1e-3, 0.05, 0.15])


def test_previous_season_impulses_join_to_the_next_season() -> None:
    t = pl.DataFrame({"coach_id": [1, 1, 1, 1, 1, 2], "season": ["2019-20", "2019-20", "2019-20", "2020-21", "2022-23", "2020-21"],
                      "signal": [True, True, False, True, False, False], "challenged": [False, True, True, False, False, False],
                      "forgone": [2.0, 1.5, 0.0, 1.0, 0.0, 0.0], "loss": [0.0, 0.0, 0.25, 0.0, 0.3, 0.0]})
    seasons = ["2019-20", "2020-21", "2021-22", "2022-23"]
    cs = run.coach_season_impulses(t, lam=2.0)
    r = cs.filter((pl.col("coach_id") == 1) & (pl.col("season") == "2019-20")).to_dicts()[0]
    assert r["miss_value"] == 2.0 and r["false_alarms"] == 1 and abs(r["fa_loss"] - 0.25) < 1e-12 and abs(r["imbalance"] - (2.0 - 0.5)) < 1e-12 and abs(r["inc_share"] - 2 / 3) < 1e-12
    nxt = run.with_previous_season(t, cs, seasons)
    # 2020-21 trials of coach 1 get 2019-20's values; 2022-23 has no 2021-22 season for coach 1; coach 2 has no previous season
    assert nxt.height == 1 and nxt["season"].to_list() == ["2020-21"] and abs(nxt["imbalance_prev"][0] - 1.5) < 1e-12


def test_design_rank_counts_a_duplicated_indicator_once() -> None:
    n = 24
    t = pl.DataFrame({"challenged": [i % 3 == 0 for i in range(n)], "signal": [i % 4 == 0 for i in range(n)], "coach_id": [i % 4 for i in range(n)],
                      "season": ["2019-20" if i < 12 else "2020-21" for i in range(n)], "kind": ["oob" if i % 2 else "foul" for i in range(n)],
                      "period": [4] * n, "subtype": [("oob" if i % 2 else ("shooting" if i % 4 == 0 else "other")) for i in range(n)]})
    from nbachallenge import sdt
    base = run.design_rank(sdt.model(t))
    # subtype has three levels, one of them identical to oob: two added columns per design, one new dimension each
    assert run.design_rank(sdt.model(t, d_dummies=["subtype"], c_dummies=["subtype"])) - base == 2
