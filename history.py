"""One saved copy of every rated PrizePicks line per day, graded after the games.

Each time the Lines & legs tab rates the board, every line is saved (or updated if
it's already saved for that day). One row per game day / player / stat / line type,
so re-loading the board never creates duplicates. Lines for games that have already
started drop off PrizePicks' board, but their saved rows stay.
"""

from __future__ import annotations

import pandas as pd

from data import connect, name_key
from tracker import grade_legs

SCHEMA = """
CREATE TABLE IF NOT EXISTS daily_legs (
    game_date TEXT, player TEXT, player_key TEXT, team TEXT, opponent TEXT,
    stat TEXT, line REAL, odds_type TEXT, side TEXT, prob REAL, p_model REAL,
    p_book REAL, book_line REAL, projection REAL, saved_at TEXT,
    UNIQUE (game_date, player_key, stat, odds_type)
);
"""
COLUMNS = ["game_date", "player", "team", "opponent", "stat", "line", "odds_type", "side",
           "prob", "p_model", "p_book", "book_line", "projection"]


def _num(x):
    return None if x is None or pd.isna(x) else float(x)


def _txt(x):
    return None if x is None or (not isinstance(x, str) and pd.isna(x)) else str(x)


def save_snapshot(legs: pd.DataFrame) -> int:
    """Save or update every rated line. Returns rows written."""
    rated = legs[legs["prob"].notna()] if "prob" in legs.columns else legs.iloc[0:0]
    if rated.empty:
        return 0
    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    rows = []
    for r in rated.itertuples(index=False):
        g = lambda c: getattr(r, c, None)
        rows.append((
            _txt(g("game_date")), _txt(g("player")), name_key(g("player")), _txt(g("team")),
            _txt(g("opponent")), _txt(g("stat")), _num(g("line")), _txt(g("odds_type")) or "standard",
            _txt(g("side")), _num(g("prob")), _num(g("p_model")), _num(g("p_book")),
            _num(g("book_line")), _num(g("projection")), now,
        ))
    with connect() as con:
        con.executescript(SCHEMA)
        con.executemany(
            """INSERT INTO daily_legs (game_date, player, player_key, team, opponent, stat,
                   line, odds_type, side, prob, p_model, p_book, book_line, projection, saved_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT (game_date, player_key, stat, odds_type) DO UPDATE SET
                   team=excluded.team, opponent=excluded.opponent, line=excluded.line,
                   side=excluded.side, prob=excluded.prob, p_model=excluded.p_model,
                   p_book=excluded.p_book, book_line=excluded.book_line,
                   projection=excluded.projection, saved_at=excluded.saved_at""",
            rows,
        )
    return len(rows)


def saved_days() -> list[str]:
    try:
        with connect() as con:
            con.executescript(SCHEMA)
            return [r[0] for r in con.execute(
                "SELECT DISTINCT game_date FROM daily_legs ORDER BY game_date DESC")]
    except Exception:
        return []


def day_complete(day: str, logs: pd.DataFrame) -> bool:
    """True once every game that day is over (3 AM Eastern the next morning) and
    the downloaded stats include that day."""
    if logs.empty or logs["GAME_DATE"].max() < day:
        return False
    over = pd.Timestamp(day).tz_localize("America/New_York") + pd.Timedelta(hours=27)
    return pd.Timestamp.now(tz="America/New_York") >= over


def load_day(day: str, logs: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """All saved lines for a day and whether the day is complete.
    result: hit / miss / push / dnp, or pending for every row until the day is done."""
    with connect() as con:
        con.executescript(SCHEMA)
        df = pd.read_sql("SELECT * FROM daily_legs WHERE game_date = ?", con, params=(day,))
    complete = day_complete(day, logs)
    if df.empty:
        return df, complete
    if complete:
        df = grade_legs(df, logs)
        df["result"] = df["result"].replace("pending", "dnp")  # no box score = didn't play
    else:
        df["actual"], df["result"] = None, "pending"
    return df.sort_values("prob", ascending=False).reset_index(drop=True), complete


def accuracy(graded: pd.DataFrame, min_prob: float = 0.0) -> tuple[int, int]:
    """(hits, decided) among legs at or above min_prob. Pushes and DNPs don't count."""
    sub = graded[(graded["prob"] >= min_prob) & graded["result"].isin(["hit", "miss"])]
    return int((sub["result"] == "hit").sum()), int(len(sub))
