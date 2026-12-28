"""Input files pinned by sha256: a file that differs from its pin is refused."""

import hashlib
from pathlib import Path


class DataError(ValueError):
    """An input that does not match its pin, or data that breaks an invariant the pipeline relies on."""


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verified(directory: Path, pins: dict[str, str], names: list[str]) -> list[Path]:
    """Paths of the named files, each checked against its pin; refuses unpinned names, missing files, changed
    files, and any file in the directory that has no pin."""
    stray = sorted(p.name for p in directory.iterdir() if p.is_file() and p.name not in pins)
    if stray:
        raise DataError(f"{directory}: files not pinned: {stray}")
    out = []
    for n in names:
        if n not in pins:
            raise DataError(f"{n} is not pinned")
        p = directory / n
        if not p.is_file():
            raise DataError(f"{p} is missing")
        if _sha256(p) != pins[n]:
            raise DataError(f"{p}: sha256 differs from the pin")
        out.append(p)
    return out
