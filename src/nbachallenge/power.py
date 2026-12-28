"""The power of the likelihood-ratio test of SD of d' = 0: 500 simulated samples for each of five cases, in batches of 20
with their own seeds, so the result does not depend on the number of processes. Finished batches are kept in
<root>/pipeline/results/power_batches.jsonl, and a rerun continues from them. Writes power_500.json there.

Usage: python -I -m nbachallenge.power data/challenges [<processes>]   (after the claim1 section of nbachallenge.run)
"""

import json
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl

from nbachallenge import data as d
from nbachallenge import opportunities as op
from nbachallenge import sdt

SEED = 20261224
CASES = [(0.2, 0.0), (0.3, 0.0), (0.4, 0.0), (0.3, -0.5), (0.3, 0.5)]  # SD of d', its correlation with c
BATCHES, REPS = 25, 20


def batch(base: Path, job: tuple[int, int]) -> dict:
    """One batch of simulated samples of a case."""
    case, b = job
    sd, rho = CASES[case]
    m = sdt.model(op.sample(pl.read_parquet(base / "trials.parquet"), d.MAIN_SEASONS, timeout=True))
    th = np.array(json.loads((base / "results" / "claim1.json").read_text())["lead"]["th"])
    return {"case": case, "batch": b} | sdt.power(m, th, sd, REPS, np.random.default_rng([SEED, case, b]), rho=rho)


def combine(done: dict[tuple[int, int], list[float]]) -> dict:
    """The five cases over their batches, in batch order."""
    out = {}
    for case, (sd, rho) in enumerate(CASES):
        lrs = [x for b in range(BATCHES) for x in done[case, b]]
        a = np.array(lrs)
        out[str(sd) if rho == 0 else f"{sd} rho {rho:+.1f}"] = {
            "sd_d": sd, "rho": rho, "reps": len(lrs), "power": float((a > sdt.CRIT_MIX).mean()), "power_half_chi2": float((a > sdt.CRIT_HALF).mean()),
            "lr_median": float(np.median(a)), "lrs": lrs}
    return out


def main(argv: list[str]) -> None:
    if len(argv) not in (1, 2):
        raise SystemExit(__doc__)
    base = Path(argv[0]) / "pipeline"
    log = base / "results" / "power_batches.jsonl"
    done = {(r["case"], r["batch"]): r["lrs"] for r in map(json.loads, log.read_text().splitlines())} if log.exists() else {}
    todo = [(case, b) for b in range(BATCHES) for case in range(len(CASES)) if (case, b) not in done]
    t0 = time.time()
    with Pool(int(argv[1]) if len(argv) == 2 else 1) as pool, log.open("a") as f:
        for i, r in enumerate(pool.imap_unordered(partial(batch, base), todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            done[r["case"], r["batch"]] = r["lrs"]
            print(f"{i} of {len(todo)} batches ({time.time() - t0:.0f} s)", flush=True)
    res = combine(done)
    (base / "results" / "power_500.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for k, r in res.items():
        print(f"SD of d' {k}: power {r['power']:.3f}, median LR {r['lr_median']:.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
