"""One saved copy of every rated PrizePicks line per day, graded after the games.

Each time the Lines & legs tab rates the board, every line is saved (or updated if
it's already saved for that day). One row per game day / player / stat / line type,
so re-loading the board never creates duplicates. Lines for games that have already
started drop off PrizePicks' board, but their saved rows stay.

Each row also records which model settings rated it (settings_id, pointing to one row
of settings_log), so tuning can tell results from different settings apart. The app
doesn't display this.
"""

from __future__ import annotations

import hashlib
import json

import pandas as pd

from testudo.feeds.nba_stats import connect, name_key
from testudo.store.tracker import day_complete, grade_legs

SCHEMA = """
CREATE TABLE IF NOT EXISTS daily_legs (
    game_date TEXT, player TEXT, player_key TEXT, team TEXT, opponent TEXT,
    stat TEXT, line REAL, odds_type TEXT, side TEXT, prob REAL, p_model REAL,
    p_book REAL, book_line REAL, projection REAL, saved_at TEXT,
    UNIQUE (game_date, player_key, stat, odds_type)
);
CREATE TABLE IF NOT EXISTS settings_log (
    settings_id TEXT PRIMARY KEY, settings TEXT, first_used TEXT
);
"""


def _ensure_schema(con) -> None:
    con.executescript(SCHEMA)
    cols = {r[1] for r in con.execute("PRAGMA table_info(daily_legs)")}
    if "settings_id" not in cols:   # older databases: rows saved before this have none
        con.execute("ALTER TABLE daily_legs ADD COLUMN settings_id TEXT")


def settings_id(settings: dict | None) -> str | None:
    """Short stable ID for one combination of settings."""
    if not settings:
        return None
    blob = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def settings_log() -> pd.DataFrame:
    """Every settings combination that has rated History legs (for tuning)."""
    with connect() as con:
        _ensure_schema(con)
        return pd.read_sql("SELECT * FROM settings_log ORDER BY first_used", con)
COLUMNS = ["game_date", "player", "team", "opponent", "stat", "line", "odds_type", "side",
           "prob", "p_model", "p_book", "book_line", "projection"]


def _num(x):
    return None if x is None or pd.isna(x) else float(x)


def _txt(x):
    return None if x is None or (not isinstance(x, str) and pd.isna(x)) else str(x)


def save_snapshot(legs: pd.DataFrame, settings: dict | None = None) -> int:
    """Save or update every rated line, recording the settings that rated it.
    Returns rows written."""
    rated = legs[legs["prob"].notna()] if "prob" in legs.columns else legs.iloc[0:0]
    if rated.empty:
        return 0
    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    sid = settings_id(settings)
    rows = []
    for r in rated.itertuples(index=False):
        g = lambda c: getattr(r, c, None)
        rows.append((
            _txt(g("game_date")), _txt(g("player")), name_key(g("player")), _txt(g("team")),
            _txt(g("opponent")), _txt(g("stat")), _num(g("line")), _txt(g("odds_type")) or "standard",
            _txt(g("side")), _num(g("prob")), _num(g("p_model")), _num(g("p_book")),
            _num(g("book_line")), _num(g("projection")), now, sid,
        ))
    with connect() as con:
        _ensure_schema(con)
        if sid:
            con.execute("INSERT OR IGNORE INTO settings_log VALUES (?,?,?)",
                        (sid, json.dumps(settings, sort_keys=True, default=str), now))
        con.executemany(
            """INSERT INTO daily_legs (game_date, player, player_key, team, opponent, stat,
                   line, odds_type, side, prob, p_model, p_book, book_line, projection, saved_at,
                   settings_id)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT (game_date, player_key, stat, odds_type) DO UPDATE SET
                   team=excluded.team, opponent=excluded.opponent, line=excluded.line,
                   side=excluded.side, prob=excluded.prob, p_model=excluded.p_model,
                   p_book=excluded.p_book, book_line=excluded.book_line,
                   projection=excluded.projection, saved_at=excluded.saved_at,
                   settings_id=excluded.settings_id""",
            rows,
        )
    return len(rows)


def saved_days() -> list[str]:
    try:
        with connect() as con:
            _ensure_schema(con)
            return [r[0] for r in con.execute(
                "SELECT DISTINCT game_date FROM daily_legs ORDER BY game_date DESC")]
    except Exception:
        return []


def load_day(day: str, logs: pd.DataFrame, grade=grade_legs) -> tuple[pd.DataFrame, bool]:
    """All saved lines for a day and whether the whole day is complete.
    result: hit / miss / push / dnp as soon as that leg's game is final, else pending."""
    with connect() as con:
        _ensure_schema(con)
        df = pd.read_sql("SELECT * FROM daily_legs WHERE game_date = ?", con, params=(day,))
    complete = day_complete(day, logs)
    if df.empty:
        return df, complete
    df = grade(df, logs)
    if complete:
        df["result"] = df["result"].replace("pending", "dnp")  # no box score = didn't play
    return df.sort_values("prob", ascending=False).reset_index(drop=True), complete


def accuracy(graded: pd.DataFrame, min_prob: float = 0.0) -> tuple[int, int]:
    """(hits, decided) among legs at or above min_prob. Pushes and DNPs don't count."""
    sub = graded[(graded["prob"] >= min_prob) & graded["result"].isin(["hit", "miss"])]
    return int((sub["result"] == "hit").sum()), int(len(sub))
