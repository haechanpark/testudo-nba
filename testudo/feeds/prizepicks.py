"""Load tonight's PrizePicks lines: from PrizePicks' board feed, or from a CSV/pasted text.

PrizePicks has no official API. The board feed below is what their app loads; it is
unofficial, may change or block requests without notice, and automated access may be
against their terms. The CSV/paste option always works.
"""

from __future__ import annotations

import io

import pandas as pd
import requests

from testudo.config import STAT_MAP

NBA_LEAGUE_ID = 7
FEED_URLS = [
    "https://partner-api.prizepicks.com/projections",
    "https://api.prizepicks.com/projections",
]
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/130.0 Safari/537.36",
    "Accept": "application/json",
}

LINE_COLUMNS = ["player", "team", "stat", "line", "odds_type", "start_time", "opponent"]


def fetch_prizepicks_nba() -> pd.DataFrame:
    """Pull the current NBA board. Raises RuntimeError with a readable message on failure."""
    errors = []
    for url in FEED_URLS:
        try:
            r = requests.get(
                url,
                params={"league_id": NBA_LEAGUE_ID, "per_page": 1000, "single_stat": "true"},
                headers=HEADERS,
                timeout=20,
            )
            r.raise_for_status()
            return parse_prizepicks_json(r.json())
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError("Couldn't load the PrizePicks board.\n" + "\n".join(errors))


def parse_prizepicks_json(payload: dict) -> pd.DataFrame:
    players = {}
    for inc in payload.get("included", []):
        if inc.get("type") in ("new_player", "player"):
            a = inc.get("attributes", {})
            players[str(inc.get("id"))] = {
                "player": a.get("display_name") or a.get("name"),
                "team": a.get("team") or a.get("team_name"),
                "is_combo": bool(a.get("combo")),
            }

    rows = []
    for proj in payload.get("data", []):
        a = proj.get("attributes", {})
        rel = proj.get("relationships", {})
        pid = str(((rel.get("new_player") or rel.get("player") or {}).get("data") or {}).get("id"))
        p = players.get(pid, {})
        if p.get("is_combo") or not p.get("player"):
            continue  # skip multi-player combo squares
        rows.append({
            "player": p["player"],
            "team": p.get("team"),
            "stat": a.get("stat_type") or a.get("stat_display_name"),
            "line": a.get("line_score"),
            "odds_type": (a.get("odds_type") or "standard").lower(),
            "start_time": a.get("start_time"),
            "opponent": a.get("description"),
        })
    df = pd.DataFrame(rows, columns=LINE_COLUMNS)
    return clean_lines(df)


def parse_lines_text(text: str) -> pd.DataFrame:
    """Accept CSV with at least player, stat, line columns.
    Also accepts headerless 'player, stat, line' rows."""
    text = text.strip()
    if not text:
        return pd.DataFrame(columns=LINE_COLUMNS)
    df = pd.read_csv(io.StringIO(text), skipinitialspace=True)
    lower = {c: c.strip().lower() for c in df.columns}
    df = df.rename(columns=lower)
    if not {"player", "stat", "line"}.issubset(df.columns):
        df = pd.read_csv(io.StringIO(text), header=None, skipinitialspace=True)
        df = df.iloc[:, :3]
        df.columns = ["player", "stat", "line"]
    for col in LINE_COLUMNS:
        if col not in df.columns:
            df[col] = None
    df["odds_type"] = df["odds_type"].fillna("standard")
    return clean_lines(df[LINE_COLUMNS])


def clean_lines(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["line"] = pd.to_numeric(df["line"], errors="coerce")
    df["stat"] = df["stat"].astype(str).str.strip()
    df["player"] = df["player"].astype(str).str.strip()
    df = df.dropna(subset=["line"])
    df["supported"] = df["stat"].isin(STAT_MAP.keys())
    return df.drop_duplicates(subset=["player", "stat", "line", "odds_type"]).reset_index(drop=True)


SAMPLE_CSV = """player,stat,line
Nikola Jokic,Pts+Rebs+Asts,50.5
Shai Gilgeous-Alexander,Points,31.5
Jayson Tatum,Rebounds,8.5
Tyrese Haliburton,Assists,9.5
Anthony Edwards,3-PT Made,3.5
"""
