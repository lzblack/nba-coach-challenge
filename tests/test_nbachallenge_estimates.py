"""Tests for nbachallenge.estimates: no entry per coach and no team effect is copied."""

import json
from pathlib import Path

from nbachallenge import estimates as e


def test_aggregates_leave_out_coaches_and_team_effects() -> None:
    x = {"a": {"mean": 0.1, "coaches": 3, "by_coach": [{"coach_id": 1, "s": 0.2}], "columns": {"coach_id": [1], "s": [0.2]}}, "b": [{"season": "2019-20", "n": 2}],
         "c": {"th": [1.0, 2.0], "shifts": {"c:oob": 0.1, "c:team=AAA": 0.3}, "sd_c": 0.2}, "d": {"th": [1.0], "shifts": {"c:oob": 0.1}}}
    assert e.aggregates(x) == {"a": {"mean": 0.1, "coaches": 3}, "b": [{"season": "2019-20", "n": 2}],
                               "c": {"th": [], "shifts": {"c:oob": 0.1}, "sd_c": 0.2}, "d": {"th": [1.0], "shifts": {"c:oob": 0.1}}}


def test_main_writes_every_result_the_exhibits_read(tmp_path: Path) -> None:
    src = tmp_path / "root" / "pipeline" / "results"
    src.mkdir(parents=True)
    for n in e.NAMES:
        (src / f"{n}.json").write_text('{"x": 1}')
    e.main([str(tmp_path / "root"), str(tmp_path / "out")])
    assert {p.stem for p in (tmp_path / "out").iterdir()} == set(e.NAMES) and json.loads((tmp_path / "out" / "claim1.json").read_text()) == {"x": 1}


def test_aggregates_leave_out_run_times() -> None:
    assert e.aggregates({"lead": {"sd_c": 0.1, "seconds": 12.3}, "rows": [{"seconds": 1.0, "n": 2}]}) == {"lead": {"sd_c": 0.1}, "rows": [{"n": 2}]}
