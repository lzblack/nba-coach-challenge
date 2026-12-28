"""Run every step in order: the tables from the raw files, the data audit, the analyses, and the paper's tables and
figures (results/). With --saved, no input file is needed: the tables but Table 1, and Figure 3, are made from
results/estimates/ and written to saved_exhibits/.

Usage: uv run python replicate.py [--resume] [--power] | --saved
--resume skips the steps whose output exists; --power simulates the power of the skill test (hours), otherwise the
saved results/estimates/power_500.json is used.
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path

from nbachallenge import audit, build, exhibits, power, run

DATA = Path(os.environ.get("NBA_DATA", "data"))  # the folder with the input files (README)
RESULTS = Path(__file__).resolve().parent / "results"
SAVED = Path(__file__).resolve().parent / "saved_exhibits"

SECTIONS = {"claim1": ["claim1"], "variants": ["variants"], "accuracy": ["accuracy"], "validation": ["validation"],
            "claim2": ["claim2"], "claim3": ["claim3"], "update": ["update"], "appendix": ["appendix"],
            "checks19_22": ["check19", "check20", "check21", "check22"], "checks23_25": ["checks23_25"], "check26": ["check26"], "check27": ["check27"],
            "check28": ["check28"], "checks29_31": ["checks29_31"], "check32": ["check32"], "check36": ["check36"], "check37": ["check37"],
            "check38": ["check38"], "check39": ["check39"], "check40": ["check40"], "check41": ["check41"]}


def estimates() -> dict[str, dict]:
    """The saved results by name."""
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((RESULTS / "estimates").glob("*.json"))}


def saved_tables(e: dict[str, dict]) -> list[str]:
    """The tables of exhibits.main that need the results only (all but Table 1)."""
    x, m = exhibits, e["checks23_25"]
    v = e["variants"] | {"2 season effects on d' as well as c": e["check39"]["season on d"]}
    return [x.table_trials(e["claim3"]), x.table_record(e["accuracy"], m), x.table_model(e["claim1"]),
            x.table_robust(v, e["check20"], e["check26"], m, e["power_500"], e["accuracy"]["season_corr_success"]), x.table_rejection(e["claim2"], e["check36"]),
            x.table_data_checks(e["check20"], e["check21"], e["check26"]), x.table_accuracy(e["accuracy"]), x.table_record_checks(m, e["accuracy"]),
            x.table_variants(v, e["check37"]),
            x.table_threshold_checks(e["claim1"], v, e["power_500"], e["check39"], e["validation"], e["check19"], e["accuracy"]["model_free"]),
            x.table_gap(e["checks29_31"]), x.table_era(e["check27"], e["check28"]), x.table_appendix(e["appendix"], e["check41"]),
            x.table_failure_checks(e["check36"], e["checks29_31"], e["claim2"], e["check26"], e["check28"], e["check27"], e["appendix"], e["check32"]),
            x.table_value(e["check19"], e["check22"]), x.table_cost_update(e["claim2"], e["update"], e["power_500"]),
            x.table_error_checks(e["claim3"], e["check40"], e["claim2"], e["update"], e["check22"], e["check38"])]


def main(argv: list[str], data: Path = DATA, results: Path = RESULTS) -> None:
    if argv == ["--saved"]:
        e = estimates()
        SAVED.mkdir(exist_ok=True)
        (SAVED / "tables.md").write_text("\n\n".join(saved_tables(e)) + "\n", encoding="utf-8")
        exhibits.figure_lags(e["checks29_31"], SAVED / "figure3_lags.png")
        print(f"wrote {SAVED}")
        return
    if set(argv) - {"--resume", "--power"}:
        raise SystemExit(__doc__)
    root, logs = data / "challenges", data / "gamelogs"
    out = root / "pipeline" / "results"
    resume = "--resume" in argv

    def step(name: str, made: list[Path], do) -> None:  # noqa: ANN001
        if resume and all(p.exists() for p in made):
            return
        t0 = time.time()
        do()
        print(f"--- {name}: {time.time() - t0:.0f} s", flush=True)

    def saved(name: str) -> None:
        shutil.copy(RESULTS / "estimates" / f"{name}.json", out / f"{name}.json")
        print(f"{name}: the saved results/estimates/{name}.json is used")

    step("build", [root / "pipeline" / "trials.parquet"], lambda: build.main([str(root), str(logs)]))
    step("audit", [results / "data_audit.txt"], lambda: audit.main([str(root), str(logs), str(results / "data_audit.txt")]))
    out.mkdir(exist_ok=True)
    for section, names in SECTIONS.items():
        do = lambda s=section: run.main([str(root), str(logs), s])  # noqa: E731
        if section == "validation" and not (data / "player_ratings.csv").exists():
            do = lambda: saved("validation")  # noqa: E731
        step(section, [out / f"{n}.json" for n in names], do)
    step("power", [out / "power_500.json"], (lambda: power.main([str(root), str(os.cpu_count() or 1)])) if "--power" in argv else (lambda: saved("power_500")))
    step("exhibits", [results / "exhibits.md"], lambda: exhibits.main([str(root), str(results)]))


if __name__ == "__main__":
    main(sys.argv[1:])
