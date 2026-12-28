"""Tests for nbalabels.pins: files checked against pinned hashes."""

import hashlib
from pathlib import Path

import pytest

from nbalabels.pins import DataError, verified


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_verified_returns_the_paths_of_files_that_match_their_pins(tmp_path: Path) -> None:
    f = tmp_path / "x.csv"
    f.write_text("a\n1\n")
    assert verified(tmp_path, {"x.csv": sha(f)}, ["x.csv"]) == [f]


def test_verified_refuses_changed_missing_unpinned_and_stray_files(tmp_path: Path) -> None:
    f = tmp_path / "x.csv"
    f.write_text("a\n1\n")
    with pytest.raises(DataError, match="sha256 differs"):
        verified(tmp_path, {"x.csv": "0" * 64}, ["x.csv"])
    with pytest.raises(DataError, match="missing"):
        verified(tmp_path, {"x.csv": sha(f), "y.csv": "0" * 64}, ["y.csv"])
    with pytest.raises(DataError, match="not pinned"):
        verified(tmp_path, {"x.csv": sha(f)}, ["z.csv"])
    (tmp_path / "stray.csv").write_text("a\n")
    with pytest.raises(DataError, match="stray.csv"):
        verified(tmp_path, {"x.csv": sha(f)}, ["x.csv"])
