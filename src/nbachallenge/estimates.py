"""Copy the results the exhibits read to a folder of JSON files, estimates and counts only: tables with one entry per
coach, the effects of single teams and the run times of the fits are left out.

Usage: python -I -m nbachallenge.estimates data/challenges <output folder>
"""

import json
import sys
from pathlib import Path

NAMES = ["accuracy", "appendix", "check19", "check20", "check21", "check22", "check26", "check27", "check28", "check32", "check36", "check37", "check38", "check39",
         "check40", "check41", "checks23_25", "checks29_31", "claim1", "claim2", "claim3", "power_500", "update", "validation", "variants"]


def aggregates(x):  # noqa: ANN001, ANN201 - JSON values
    """x without tables of coaches, without team effects (and the parameter vector that holds them) and without run times."""
    if isinstance(x, dict):
        teams = [k for k in x.get("shifts", {}) if ":team=" in k] if isinstance(x.get("shifts"), dict) else []
        if teams:
            x = x | {"shifts": {k: v for k, v in x["shifts"].items() if k not in teams}, "th": []}
        return {k: aggregates(v) for k, v in x.items() if k != "seconds" and not _coaches(v)}
    return [aggregates(v) for v in x] if isinstance(x, list) else x


def _coaches(v) -> bool:  # noqa: ANN001
    """v holds one entry per coach: rows with a coach_id, or columns with one."""
    return "coach_id" in v if isinstance(v, dict) else isinstance(v, list) and any(isinstance(e, dict) and "coach_id" in e for e in v)


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit(__doc__)
    src, dest = Path(argv[0]) / "pipeline" / "results", Path(argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    for n in NAMES:
        x = aggregates(json.loads((src / f"{n}.json").read_text(encoding="utf-8")))
        (dest / f"{n}.json").write_text(json.dumps(x, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(NAMES)} files to {dest}")


if __name__ == "__main__":
    main(sys.argv[1:])
