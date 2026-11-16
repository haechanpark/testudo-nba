"""Download NBA game logs with nba_api and cache them in a local SQLite database."""

from __future__ import annotations

import re
import sqlite3
import time
import unicodedata
from datetime import date

import pandas as pd

from testudo.config import DATA_DIR, DB_PATH

LOG_COLUMNS = [
    "SEASON_YEAR", "PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "GAME_ID",
    "GAME_DATE", "MATCHUP", "WL", "MIN", "FGM", "FGA", "FG3M", "FG3A", "FTM",
    "FTA", "OREB", "DREB", "REB", "AST", "TOV", "STL", "BLK", "PF", "PTS",
]


def connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def season_string(year_start: int) -> str:
    return f"{year_start}-{str(year_start + 1)[2:]}"


def current_seasons(today: date | None = None) -> list[str]:
    """This season and last season, e.g. ['2026-27', '2025-26'].
    Last season matters early in the year when samples are small."""
    today = today or date.today()
    start = today.year if today.month >= 9 else today.year - 1
    return [season_string(start), season_string(start - 1)]


def fetch_season_logs(season: str, season_type: str = "Regular Season") -> pd.DataFrame:
    """Every player's game log for one season, in one request."""
    from nba_api.stats.endpoints import playergamelogs  # imported lazily: slow import

    resp = playergamelogs.PlayerGameLogs(
        season_nullable=season,
        season_type_nullable=season_type,
        timeout=60,
    )
    df = resp.get_data_frames()[0]
    df = df[[c for c in LOG_COLUMNS if c in df.columns]].copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"]).dt.strftime("%Y-%m-%d")
    df["SEASON_TYPE"] = season_type
    return df


def update_game_logs(seasons: list[str] | None = None, include_playoffs: bool = False,
                     progress=None) -> int:
    """Download logs for the given seasons and replace them in the database.
    Returns the number of rows stored."""
    seasons = seasons or current_seasons()
    types = ["Regular Season"] + (["Playoffs"] if include_playoffs else [])
    frames = []
    for season in seasons:
        for st in types:
            if progress:
                progress(f"Downloading {season} {st}...")
            try:
                frames.append(fetch_season_logs(season, st))
            except Exception as exc:  # network errors, NBA.com blocking, etc.
                raise RuntimeError(
                    f"Couldn't download {season} {st} from NBA.com: {exc}. "
                    "NBA.com sometimes blocks or times out; wait a minute and retry."
                ) from exc
            time.sleep(1.0)  # be polite to NBA.com
    new = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=LOG_COLUMNS)

    with connect() as con:
        try:
            old = pd.read_sql("SELECT * FROM game_logs", con)
            old = old[~old["SEASON_YEAR"].isin(seasons)]
        except Exception:
            old = pd.DataFrame()
        combined = pd.concat([old, new], ignore_index=True)
        combined.to_sql("game_logs", con, if_exists="replace", index=False)
        con.execute(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)"
        )
        con.execute(
            "INSERT OR REPLACE INTO meta VALUES ('logs_updated', ?)",
            (pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),),
        )
    # positions are a nice-to-have for injury adjustments; never fail the update over them
    try:
        if progress:
            progress("Downloading player positions...")
        pos = fetch_positions(seasons[0])
        with connect() as con:
            pos.to_sql("player_info", con, if_exists="replace", index=False)
    except Exception:
        pass
    return len(new)


def fetch_positions(season: str) -> pd.DataFrame:
    """Listed positions (G, F, C, G-F, F-C...) for every player, in one request."""
    from nba_api.stats.endpoints import playerindex

    df = playerindex.PlayerIndex(season=season, league_id="00", timeout=60).get_data_frames()[0]
    cols = {c.upper(): c for c in df.columns}
    first = df[cols.get("PLAYER_FIRST_NAME", "PLAYER_FIRST_NAME")].astype(str)
    last = df[cols.get("PLAYER_LAST_NAME", "PLAYER_LAST_NAME")].astype(str)
    out = pd.DataFrame({
        "PLAYER_ID": df[cols["PERSON_ID"]],
        "PLAYER_NAME": (first + " " + last).str.strip(),
        "POSITION": df[cols["POSITION"]].astype(str),
    })
    out["NAME_KEY"] = out["PLAYER_NAME"].map(name_key)
    return out


def load_positions() -> dict[str, str]:
    """{name_key: position} from the last stats update (empty if never fetched)."""
    try:
        with connect() as con:
            df = pd.read_sql("SELECT NAME_KEY, POSITION FROM player_info", con)
        return {k: v for k, v in zip(df["NAME_KEY"], df["POSITION"]) if v and v != "None"}
    except Exception:
        return {}


def load_game_logs() -> pd.DataFrame:
    try:
        with connect() as con:
            # read in pieces: loading 30,000 rows at once briefly needs several times the
            # table's size in memory
            parts = list(pd.read_sql("SELECT * FROM game_logs", con, chunksize=4000))
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=LOG_COLUMNS)
    except Exception:
        return pd.DataFrame(columns=LOG_COLUMNS)
    df["NAME_KEY"] = df["PLAYER_NAME"].map(name_key)
    return df


def logs_last_updated() -> str | None:
    try:
        with connect() as con:
            row = con.execute("SELECT value FROM meta WHERE key='logs_updated'").fetchone()
        return row[0] if row else None
    except Exception:
        return None


_SUFFIXES = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def name_key(name: str) -> str:
    """Normalise a player name so 'Luka Dončić' == 'Luka Doncic' and
    'Jaren Jackson Jr.' == 'Jaren Jackson'."""
    if not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = s.lower().replace(".", "").replace("'", "").replace("-", " ")
    s = _SUFFIXES.sub("", s)
    return " ".join(s.split())
