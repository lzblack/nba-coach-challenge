# Replication package: Do challengers differ in skill or in caution? Evidence from NBA coaches

## Overview

The package builds the data and every table and figure of the paper. The raw NBA.com files are not included. Without them, `replicate.py --saved` makes every table except Table 1, and Figure 3, from the saved estimates in `results/estimates/`. The package was written with the assistance of Claude (Anthropic).

## Data availability and provenance

The NBA.com terms of use do not allow its data to be redistributed, so the package holds no rows of the NBA.com files or of the compilations made from them. Each file is read only if its sha256 equals the one in `src/nbachallenge/inputs.json`; to use files collected again, replace the hashes there.

| Source | Files | Provided | Where to get it | Folder |
| --- | --- | --- | --- | --- |
| NBA.com play-by-play and coaching staffs | `nba_play_by_play_2020` to `_2027`, `coaches_2019` to `_2027` (parquet) | No | [hoopR-nba-stats-data](https://github.com/sportsdataverse/hoopR-nba-stats-data), commit c2e35f7, `nba_stats/pbp/`, `nba_stats/coaches/` | `data/challenges/hoopr/` |
| NBA.com game officials | `officials_2020` to `_2027` (parquet) | No | the same commit, `nba_stats/officials/` | `data/challenges/officials/` |
| League challenge files, 2019-20 and 2020-21 | `CCD-19-20-Regular-Season.pdf`, `Coachs-Challenge-reviews-1.pdf` | No | [official.nba.com](https://official.nba.com/2019-20-nba-coachs-challenge-results/) | `data/challenges/official/` |
| League challenge files, 2023-24 to 2025-26 | `2023-24-NBA-Coachs-challenges-by-day-042124.pdf`, `2024-25-NBA-Coachs-Challenges-04-13-25-End-of-Season.pdf`, `2025-26-NBA-Coachs-Challenges-04-13-26.pdf` | No | ak-static.cms.nba.com, `/wp-content/uploads/sites/4/2024/04/`, `/2025/04/` and `/2026/07/` | `data/challenges/official/` |
| League challenge file, 2026-27 | `Coaches-Challenge-Weekly-Report-11-23-2026.pdf` | No | [official.nba.com](https://official.nba.com/2025-26-nba-coachs-challenge-reviews/), replaced every week | `data/challenges/official/` |
| Compilation of challenges | `challenge.csv`, `challenge_20_21.csv` to `challenge_25_26.csv` | No | [basketballrelativity/challenges](https://github.com/basketballrelativity/challenges), commit a2db496 | `data/challenges/brc/` |
| Last Two Minute reports | 13 batch files `nba_l2m_*.json` (format: `src/nbalabels/l2m.py`) and two PDF reports | No | `https://official.nba.com/l2m/json/<game id>.json`; [season pages](https://official.nba.com/2025-26-nba-officiating-last-two-minute-reports/) | `data/challenges/l2m_official/` |
| NBA.com game logs | `P_<season>_Regular.csv` (players), `T_<season>_Regular.csv` (teams), 2019-20 to 2025-26 | No | stats.nba.com, endpoint `leaguegamelog` | `data/gamelogs/` |
| Player ratings (optional, Table C.2 only) | `player_ratings.csv` (PLAYER_ID, season, net) | No | regularized adjusted plus-minus estimated from the lineups of [ramirobentes/nba_data](https://github.com/ramirobentes/nba_data) | `data/` |
| Hand-coded by the author | `challenger_adjudicated.csv`: corrections of challenge records | Yes | | `src/nbachallenge/` |
| Hand-coded by the author | `compilation_opponents.csv`: rows of the compilation that name the wrong opponent | Yes | | `src/nbachallenge/` |
| Hand-coded by the author | `coach_fill.csv`: head coaches by date, from [Pro Sports Transactions](https://www.prosportstransactions.com) | Yes | | `src/nbachallenge/` |
| Hand-coded by the author | `out_of_bounds_teams.csv`: the team an out-of-bounds call went against, where the report lists the other team | Yes | | `src/nbachallenge/` |
| Hand-coded by the author | `unreversible_misses.csv`: incorrect fouls whose correct call was worse for the team | Yes | | `src/nbachallenge/` |

## Computational requirements

Python 3.15 and [uv](https://docs.astral.sh/uv/); `uv.lock` fixes every package version, and `uv sync` installs them. Memory: 1.5 GB. Run times are from a two-core ARM server (Linux). The random seeds are `SEED` in `src/nbachallenge/run.py` and `src/nbachallenge/power.py`.

## Description of programs

| Program | What it does | Output | Time |
| --- | --- | --- | --- |
| `replicate.py` | runs all steps below in order | | 80 min |
| `nbachallenge.build` | from the raw files to the analysis sample | `data/challenges/pipeline/` | 1 min |
| `nbachallenge.audit` | counts of every step, and every value set by hand | `results/data_audit.txt` | 2 min |
| `nbachallenge.run` | the analyses, by section | `data/challenges/pipeline/results/` | 75 min (longest: variants 18, claim1 12, checks23_25 10) |
| `nbachallenge.power` | power of the test on skill (`--power`; the saved result is used otherwise) | the same folder | 9 h on one core |
| `nbachallenge.exhibits` | tables and figures | `results/exhibits.md`, `results/fig/` | 5 s |

The other modules, imported by these programs:

| Module | What it holds |
| --- | --- |
| `data`, `challenges` | readers of the input files; the challenge table and the head coach of each team-game |
| `l2m`, `nbalabels.l2m`, `nbalabels.pins` | Last Two Minute reports; the check of each input file against its sha256 |
| `opportunities`, `panel` | the calls a coach could challenge, with covariates; the coach-game panel |
| `sdt` | signal detection: the hierarchical model and its variants |
| `accuracy`, `measures` | success rate and frequency across coaches; what the success rate measures |
| `rejection`, `appendix` | the response to a failed challenge; the analyses that only the appendix reports |
| `budget`, `value` | the optimal policy under the challenge limits and impulse balance; the value of a timeout, of thresholds and of skill |
| `validation` | coaching quality against the estimates of Section 5 (optional, Table C.2 only) |
| `stats`, `estimates` | regressions with clustered standard errors; export of the estimates to `results/estimates/` |

## Instructions to replicators

1. Put the input files in the folders above. The data folder is `DATA` in `replicate.py` (or the environment variable `NBA_DATA`).
2. Run the tests: `uv run pytest`
3. Run everything: `uv run python replicate.py`
4. Without the input files: `uv run python replicate.py --saved` writes `saved_exhibits/`

## List of tables and figures

All are written by `nbachallenge.exhibits`; the sections are those of `nbachallenge.run`.

| Exhibit | Sections | Output |
| --- | --- | --- |
| Table 1, Figure 2 | (tables of `nbachallenge.build`) | `results/exhibits.md`, `results/fig/figure2_coaches` |
| Table 2; Table 3, Figure 1 | claim3; accuracy, checks23_25 | `results/exhibits.md`, `results/fig/figure1_persistence` |
| Table 4; Table 5 | claim1; variants, checks19_22, checks23_25, check26, check39, power | `results/exhibits.md` |
| Table 6; Figure 3 | claim2, check36; checks29_31 | `results/exhibits.md`, `results/fig/figure3_lags` |
| Table A.1 | checks19_22, check26 | `results/exhibits.md` |
| Tables B.1, B.2 | accuracy, checks23_25 | `results/exhibits.md` |
| Tables C.1, C.2 | variants, check37, check39; claim1, accuracy, validation, checks19_22, power | `results/exhibits.md` |
| Tables D.1, D.2, D.3 | checks29_31; check27, check28; appendix, check41 | `results/exhibits.md` |
| Table D.4 | claim2, appendix, check26, check27, check28, checks29_31, check32, check36 | `results/exhibits.md` |
| Tables E.1, E.2, E.3 | checks19_22; claim2, update, power; claim3, check38, check40 | `results/exhibits.md` |

## Licence

MIT (`LICENSE`) for the code, the hand-coded files and the results. The NBA.com data are subject to the NBA.com terms of use.
