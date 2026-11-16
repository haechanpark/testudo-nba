"""Things the app remembers between sessions, kept in the same SQLite file.

- the last PrizePicks board you loaded (fetched, uploaded or pasted), so reopening the
  app doesn't need a new fetch; it's dropped once all its games are in the past
- your manual Use ticks on the Lines & legs table
- the Lines & legs and Lineups controls (auto-select threshold, entry type, picks, ...)

With the same board, ticks and controls, the Lineups tab rebuilds exactly the same
lineups, so they stay put until the board or your choices change.
"""

from __future__ import annotations

import json

import pandas as pd

from testudo.feeds.nba_stats import connect

SCHEMA = "CREATE TABLE IF NOT EXISTS app_state (key TEXT PRIMARY KEY, value TEXT)"


def get(key: str, default=None):
    try:
        with connect() as con:
            con.execute(SCHEMA)
            row = con.execute("SELECT value FROM app_state WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else default
    except Exception:
        return default


def put(key: str, value) -> None:
    try:
        with connect() as con:
            con.execute(SCHEMA)
            con.execute("INSERT OR REPLACE INTO app_state VALUES (?, ?)", (key, json.dumps(value)))
    except Exception:
        pass   # remembering is a convenience; never break the app over it


# ---------------------------------------------------------------- the board
def save_board(lines: pd.DataFrame, source: str) -> None:
    try:
        with connect() as con:
            lines.to_sql("board", con, if_exists="replace", index=False)
        put("board_meta", {"source": source,
                           "saved_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                           "rows": int(len(lines))})
    except Exception:
        pass


def _still_current(lines: pd.DataFrame, meta: dict) -> bool:
    """Keep a saved board while any of its games is today or later (Eastern time). Pasted
    lines without game times are kept for the day they were loaded."""
    today = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    times = pd.to_datetime(lines.get("start_time"), errors="coerce", utc=True)
    if times is not None and times.notna().any():
        days = times.dropna().dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
        return bool((days >= today).any())
    return str(meta.get("saved_at", ""))[:10] == pd.Timestamp.now().strftime("%Y-%m-%d")


def load_board() -> tuple[pd.DataFrame | None, dict]:
    meta = get("board_meta", {}) or {}
    try:
        with connect() as con:
            lines = pd.read_sql("SELECT * FROM board", con)
    except Exception:
        return None, {}
    if lines.empty or not _still_current(lines, meta):
        return None, {}
    lines["line"] = pd.to_numeric(lines["line"], errors="coerce")
    return lines, meta
