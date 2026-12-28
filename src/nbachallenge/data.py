"""Input files of the pipeline and their readers. Polars.

A file is read only if its sha256 matches the pin in `inputs.json`; a directory holding a file without a pin is refused.
- hoopr: NBA.com play-by-play (2019-20 to 2026-27), coaching staffs and game officials (sportsdataverse
  hoopR-nba-stats-data, commit c2e35f7);
- brc: the basketballrelativity per-challenge compilation (commit a2db496, seven regular-season files);
- official: the league's per-challenge PDFs: every season but 2021-22 and 2022-23, 2026-27 to 2026-11-22. The files
  from 2023-24 on hold preseason rows too, and that of 2023-24 the first playoff games;
- l2m_console: the L2M reports of official.nba.com, saved from a browser;
- gamelogs: NBA.com player and team game logs, for game dates, minutes and margins.

Layout under the challenges root (data/challenges): hoopr/, officials/, brc/, official/, l2m_official/.

NBA.com's terms of use do not allow its data to be redistributed.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from nbalabels.l2m import load_batches
from nbalabels.pins import DataError, verified

__all__ = ["DataError"]

PINS = Path(__file__).with_name("inputs.json")
SEASONS = ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
MAIN_SEASONS = SEASONS[:-1]  # 2026-27 (to 2026-11-28) is a partial season: appendix only
END_YEAR = {s: int(s[:4]) + 1 for s in SEASONS}
COMPILATION = {"2019-20": "challenge.csv", "2020-21": "challenge_20_21.csv", "2021-22": "challenge_21_22.csv",
               "2022-23": "challenge_22_23.csv", "2023-24": "challenge_23_24.csv", "2024-25": "challenge_24_25.csv",
               "2025-26": "challenge_25_26.csv"}
OFFICIAL = {"2019-20": "CCD-19-20-Regular-Season.pdf", "2020-21": "Coachs-Challenge-reviews-1.pdf",
            "2023-24": "2023-24-NBA-Coachs-challenges-by-day-042124.pdf",
            "2024-25": "2024-25-NBA-Coachs-Challenges-04-13-25-End-of-Season.pdf", "2025-26": "2025-26-NBA-Coachs-Challenges-04-13-26.pdf",
            "2026-27": "Coaches-Challenge-Weekly-Report-11-23-2026.pdf"}
PBP_COLS = ["game_id", "order_index", "period", "clock", "team_id", "team_tricode", "location", "action_type", "sub_type",
            "is_foul", "description", "person_id", "player_name", "score_home", "score_away", "is_free_throw", "possession_number"]


# pins

def load_pins(path: Path = PINS) -> dict[str, dict[str, str]]:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Inputs:
    root: Path  # data/challenges
    gamelogs: Path  # data/gamelogs
    pins: dict[str, dict[str, str]]

    def path(self, group: str, sub: str, name: str) -> Path:
        return verified(self.root / sub, self.pins[group], [name])[0]


def inputs(root: Path, gamelogs: Path) -> Inputs:
    return Inputs(root, gamelogs, load_pins())


# seasons and clocks

def season_of_gid(col: pl.Expr) -> pl.Expr:
    """Season label from an NBA game id (0022300001 is 2023-24)."""
    y = col.str.slice(3, 2).cast(pl.Int64) + 2000
    return pl.format("{}-{}", y, ((y + 1) % 100).cast(pl.String).str.zfill(2)).alias("season")


def pbp_seconds(clock: pl.Expr) -> pl.Expr:
    """Seconds left in the period from an ISO clock (PT01M05.40S), rounded to 0.1 s."""
    return (clock.str.extract(r"PT(\d+)M", 1).cast(pl.Float64) * 60
            + clock.str.extract(r"M([\d.]+)S", 1).cast(pl.Float64)).round(1)


# readers

def pbp(inp: Inputs, season: str) -> pl.LazyFrame:
    """Regular-season play-by-play rows with `sec` (seconds left in the period)."""
    p = inp.path("hoopr", "hoopr", f"nba_play_by_play_{END_YEAR[season]}.parquet")
    return (pl.scan_parquet(p).filter(pl.col("game_id").str.starts_with("002")).select(PBP_COLS)
            .with_columns(pbp_seconds(pl.col("clock")).alias("sec")))


def coaches(inp: Inputs) -> pl.DataFrame:
    """Head and interim head coaches of every hoopR coaches file (2019 to 2027), with the file year."""
    out = [pl.read_parquet(inp.path("hoopr", "hoopr", f"coaches_{y}.parquet")).with_columns(pl.lit(y).alias("file"))
           for y in range(2019, 2028)]
    return (pl.concat(out).filter(pl.col("coach_type").is_in(["Head Coach", "Interim Head Coach"]))
            .select("team_id", "coach_id", "coach_name", "coach_type", "file"))


def staff(inp: Inputs) -> pl.DataFrame:
    """Every coaching listing of every hoopR coaches file (head, associate, lead and other assistant coaches; not
    trainers or strength staff), with the file year."""
    out = [pl.read_parquet(inp.path("hoopr", "hoopr", f"coaches_{y}.parquet")).with_columns(pl.lit(y).alias("file"))
           for y in range(2019, 2028)]
    return (pl.concat(out).filter(pl.col("coach_type").str.contains("Coach") & ~pl.col("coach_type").str.contains("Strength"))
            .select("team_id", "coach_id", "coach_name", "coach_type", "file"))


def officials(inp: Inputs) -> pl.DataFrame:
    """The officials of every regular-season game (three per game, sorted by id: the crew chief is not marked)."""
    return pl.concat([pl.read_parquet(inp.path("hoopr", "officials", f"officials_{END_YEAR[s]}.parquet")) for s in SEASONS]
                     ).filter(pl.col("game_id").str.starts_with("002"))


def compilation_text(inp: Inputs, season: str) -> str:
    return inp.path("brc", "brc", COMPILATION[season]).read_bytes().decode("utf-8", errors="replace")


def official_lines(inp: Inputs, season: str) -> list[str]:
    """Text lines of an official per-challenge PDF (pdfplumber)."""
    import pdfplumber

    with pdfplumber.open(inp.path("official", "official", OFFICIAL[season])) as pdf:
        return [ln for page in pdf.pages for ln in (page.extract_text() or "").splitlines()]


# official L2M reports published only as PDFs (their JSON answers 403)
L2M_PDF = {"Spurs-121-Suns-119-OT.pdf": "0021900380", "L2M-MIA-POR-02-09-2020.pdf": "0021900792"}


def l2m_console(inp: Inputs) -> tuple[list[dict], dict]:
    names = sorted(n for n in inp.pins["l2m_console"] if n.endswith(".json"))
    return load_batches(verified(inp.root / "l2m_official", inp.pins["l2m_console"], names))


def nicknames(names: dict[str, str]) -> dict[str, str]:
    """Abbreviation by full team name and by nickname ("Grizzlies"), as the L2M reports name a team."""
    out = dict(names)
    for full, abbr in names.items():
        out[full.split(" ")[-1]] = abbr
        if full.endswith("Trail Blazers"):
            out["Trail Blazers"] = abbr
    return out


def team_names(inp: Inputs) -> dict[str, str]:
    """Abbreviation by the team names in the game logs, nicknames included."""
    names: dict[str, str] = {}
    for season in MAIN_SEASONS:
        t = pl.read_csv(verified(inp.gamelogs, inp.pins["gamelogs"], [f"T_{season}_Regular.csv"])[0], infer_schema=False)
        names |= dict(t.select("TEAM_NAME", "TEAM_ABBREVIATION").unique().rows())
    return nicknames(names)


def l2m_dates(inp: Inputs) -> pl.DataFrame:
    """game_id, date of every game with graded plays in the L2M reports saved from the browser (GameDate)."""
    rows, _ = l2m_console(inp)
    return (pl.DataFrame({"game_id": [r["game_id"] for r in rows], "d": [r.get("game_date") or None for r in rows]}, schema={"game_id": pl.String, "d": pl.String})
            .drop_nulls().unique().select("game_id", pl.col("d").str.to_date("%Y-%m-%d").alias("date")))


def l2m_pdf_texts(inp: Inputs) -> dict[str, str]:
    """game_id to the text (pdfplumber) of the official L2M reports pinned as PDFs."""
    import pdfplumber
    names = sorted(n for n in inp.pins["l2m_console"] if n.endswith(".pdf"))
    out = {}
    for p in verified(inp.root / "l2m_official", inp.pins["l2m_console"], names):
        with pdfplumber.open(p) as pdf:
            out[L2M_PDF[p.name]] = "\n".join(pg.extract_text() or "" for pg in pdf.pages)
    return out


# games

def pbp_teams(p: pl.LazyFrame) -> pl.DataFrame:
    """game_id, home, home_id, away, away_id from the play-by-play location field (the modal team on h and v rows)."""
    t = (p.filter(pl.col("location").is_in(["h", "v"]) & (pl.col("team_tricode") != "") & (pl.col("team_id").fill_null(0) > 0))
         .group_by("game_id", "location").agg(pl.col("team_tricode").mode().sort().first().alias("tri"),
                                               pl.col("team_id").mode().sort().first().alias("tid"))
         .collect())
    return (t.filter(pl.col("location") == "h").select("game_id", pl.col("tri").alias("home"), pl.col("tid").alias("home_id"))
            .join(t.filter(pl.col("location") == "v").select("game_id", pl.col("tri").alias("away"), pl.col("tid").alias("away_id")),
                  on="game_id"))


def games(inp: Inputs, season: str, p: pl.LazyFrame) -> pl.DataFrame:
    """game_id, date, home, home_id, away, away_id, neutral for every regular-season game of the season.

    With game logs (to 2025-26): teams and dates from the logs, the home team from "vs." in the matchup. Neutral-site
    games list both teams as visitors ("@"); there the play-by-play's home side is used. A game whose logged home team
    differs from the play-by-play's is refused. Without logs (2026-27): the play-by-play's games, undated here
    (challenges.fill_dates dates those the challenge log or the L2M reports date)."""
    pt = pbp_teams(p)
    name = f"T_{season}_Regular.csv"
    if name not in inp.pins["gamelogs"]:
        return pt.with_columns(pl.lit(None, pl.Date).alias("date"), pl.lit(False).alias("neutral")).select(
            "game_id", "date", "home", "home_id", "away", "away_id", "neutral")
    t = pl.read_csv(verified(inp.gamelogs, inp.pins["gamelogs"], [name])[0], infer_schema=False).select(
        pl.col("GAME_ID").alias("game_id"), pl.col("GAME_DATE").str.to_date().alias("date"),
        pl.col("TEAM_ABBREVIATION").alias("team"), pl.col("TEAM_ID").cast(pl.Int64).alias("team_id"),
        pl.col("MATCHUP").str.contains(" vs. ", literal=True).alias("is_home"))
    n_home = t.group_by("game_id").agg(pl.col("is_home").sum().alias("n_home"), pl.len().alias("rows"))
    if n_home.filter((pl.col("rows") != 2) | (pl.col("n_home") > 1)).height:
        raise DataError(f"{name}: games without two rows or with two home teams")
    neutral = n_home.filter(pl.col("n_home") == 0)["game_id"]
    h = t.filter(pl.col("is_home")).select("game_id", "date", pl.col("team").alias("home"), pl.col("team_id").alias("home_id"))
    a = t.filter(~pl.col("is_home") & ~pl.col("game_id").is_in(neutral.implode())).select(
        "game_id", pl.col("team").alias("away"), pl.col("team_id").alias("away_id"))
    g = h.join(a, on="game_id").with_columns(pl.lit(False).alias("neutral"))
    nt = (pt.filter(pl.col("game_id").is_in(neutral.implode()))
          .join(t.select("game_id", "date").unique(), on="game_id").with_columns(pl.lit(True).alias("neutral")))
    lost = neutral.len() - nt.height
    if lost:
        raise DataError(f"{name}: {lost} neutral-site games have no play-by-play teams")
    chk = g.join(pt.select("game_id", pl.col("home_id").alias("p_home")), on="game_id")
    bad = chk.filter(pl.col("home_id") != pl.col("p_home"))
    if bad.height:
        raise DataError(f"{name}: home team differs from the play-by-play in {bad['game_id'].to_list()[:5]}")
    cols = ["game_id", "date", "home", "home_id", "away", "away_id", "neutral"]
    return pl.concat([g.select(cols), nt.select(cols)])
