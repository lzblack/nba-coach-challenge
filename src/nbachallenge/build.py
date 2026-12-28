"""Build the tables: the challenge table, team-games with head coaches, the L2M rows, the trials with their covariates,
the coach-game panel and the L2M games' values, written to <root>/pipeline.

Usage: python -I -m nbachallenge.build data/challenges data/gamelogs
"""

import sys
from pathlib import Path

import polars as pl

from nbachallenge import challenges, l2m, opportunities
from nbachallenge import data as d


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit(__doc__)
    inp = d.inputs(Path(argv[0]), Path(argv[1]))
    out = inp.root / "pipeline"
    out.mkdir(exist_ok=True)
    ch, tg, diag = challenges.build(inp)
    for s, info in diag.items():
        print(s, {k: v for k, v in info.items() if not k.startswith("agreement")})
        for k, v in info.items():
            if k.startswith("agreement"):
                print(f"  {k}:\n{v}")
    print(ch.group_by("season", "source").agg(pl.len().alias("rows"), pl.col("won").sum().alias("won"),
                                               pl.col("challenger").is_null().sum().alias("no_challenger")).sort("season", "source"))
    print(tg.group_by("season").agg(pl.len().alias("team_games"), pl.col("coach_id").is_null().sum().alias("no_coach")).sort("season"))
    rows, ldiag = l2m.build(inp)
    print("L2M:", ldiag["console"])
    print(ldiag["by_season"])
    tr, pn, games, tdiag = opportunities.build(inp, ch, tg, rows)
    print("trials:", tdiag)
    for name, df in (("challenges", ch), ("team_games", tg), ("l2m", rows), ("trials", tr), ("panel", pn), ("l2m_games", games)):
        df.write_parquet(out / f"{name}.parquet")
        print(f"wrote {out / name}.parquet ({df.height} rows)")


if __name__ == "__main__":
    main(sys.argv[1:])
