"""Save the lineups you play, grade them once game logs update, and check whether
the model's probabilities match reality (calibration)."""

from __future__ import annotations

import json

import pandas as pd

from data import connect, name_key
from lineups import max_payout, payout_label
from model import stat_values

SCHEMA = """
CREATE TABLE IF NOT EXISTS lineups (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    saved_at TEXT, entry TEXT, payouts TEXT, stake REAL, model_ev REAL
);
CREATE TABLE IF NOT EXISTS lineup_legs (
    lineup_id INTEGER, player TEXT, team TEXT, stat TEXT, line REAL,
    side TEXT, prob REAL, game_date TEXT
);
"""


def _init(con):
    con.executescript(SCHEMA)
    cols = {r[1] for r in con.execute("PRAGMA table_info(lineup_legs)")}
    if "p_book" not in cols:   # added with sportsbook odds
        con.execute("ALTER TABLE lineup_legs ADD COLUMN p_book REAL")


def _leg_key(player, stat, line, side, game_date) -> tuple:
    return (name_key(player), str(stat), round(float(line), 2), str(side), str(game_date))


def _lineup_key(legs) -> frozenset:
    """Same players, stats, lines, sides and game day = same lineup."""
    return frozenset(_leg_key(l.player, l.stat, l.line, l.side, l.game_date)
                     for l in legs.itertuples(index=False))


def _existing_keys(con) -> set:
    legs = pd.read_sql("SELECT * FROM lineup_legs", con)
    return {_lineup_key(g) for _, g in legs.groupby("lineup_id")}


def remove_duplicates() -> int:
    """Delete lineups saved more than once, keeping the first copy."""
    with connect() as con:
        _init(con)
        legs = pd.read_sql("SELECT * FROM lineup_legs", con)
        seen, dupes = set(), []
        for lid, g in sorted(legs.groupby("lineup_id"), key=lambda x: x[0]):
            k = _lineup_key(g)
            (dupes.append(int(lid)) if k in seen else seen.add(k))
        for lid in dupes:
            con.execute("DELETE FROM lineup_legs WHERE lineup_id = ?", (lid,))
            con.execute("DELETE FROM lineups WHERE id = ?", (lid,))
    return len(dupes)


def delete_lineups(ids) -> int:
    """Permanently remove lineups (and their legs) from the tracker."""
    ids = [int(i) for i in ids]
    with connect() as con:
        _init(con)
        for lid in ids:
            con.execute("DELETE FROM lineup_legs WHERE lineup_id = ?", (lid,))
            con.execute("DELETE FROM lineups WHERE id = ?", (lid,))
    return len(ids)


def save_lineups(lineups, entry: str, payouts: dict, stake: float) -> tuple[int, int]:
    """Save lineups, skipping any already in the tracker. Returns (saved, skipped)."""
    saved = skipped = 0
    with connect() as con:
        _init(con)
        existing = _existing_keys(con)
        now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
        for lu in lineups:
            key = _lineup_key(lu.legs)
            if key in existing:
                skipped += 1
                continue
            existing.add(key)
            saved += 1
            cur = con.execute(
                "INSERT INTO lineups (saved_at, entry, payouts, stake, model_ev) VALUES (?,?,?,?,?)",
                (now, entry, json.dumps(payouts), stake, lu.ev),
            )
            lid = cur.lastrowid
            for leg in lu.legs.itertuples(index=False):
                p_book = getattr(leg, "p_book", None)
                con.execute(
                    "INSERT INTO lineup_legs (lineup_id, player, team, stat, line, side, "
                    "prob, game_date, p_book) VALUES (?,?,?,?,?,?,?,?,?)",
                    (lid, leg.player, leg.team, leg.stat, float(leg.line), leg.side,
                     float(leg.prob), leg.game_date,
                     None if p_book is None or pd.isna(p_book) else float(p_book)),
                )
    return saved, skipped


def load_history() -> tuple[pd.DataFrame, pd.DataFrame]:
    with connect() as con:
        _init(con)
        lineups = pd.read_sql("SELECT * FROM lineups", con)
        legs = pd.read_sql("SELECT * FROM lineup_legs", con)
    return lineups, legs


def grade_legs(legs: pd.DataFrame, logs: pd.DataFrame) -> pd.DataFrame:
    """Add actual, result ('hit', 'miss', 'push', 'dnp', 'pending')."""
    legs = legs.copy()
    if legs.empty:
        legs["actual"], legs["result"] = [], []
        return legs
    latest = logs["GAME_DATE"].max() if not logs.empty else ""
    actuals, results = [], []
    for leg in legs.itertuples(index=False):
        g = logs[(logs["NAME_KEY"] == name_key(leg.player)) & (logs["GAME_DATE"] == leg.game_date)]
        if g.empty:
            actuals.append(None)
            # if logs already cover later dates, the player didn't play
            results.append("dnp" if latest and latest > leg.game_date else "pending")
            continue
        val = float(stat_values(g, leg.stat).iloc[0])
        actuals.append(val)
        if val == leg.line:
            results.append("push")
        elif (val > leg.line) == (leg.side == "more"):
            results.append("hit")
        else:
            results.append("miss")
    legs["actual"] = actuals
    legs["result"] = results
    return legs


def grade_lineups(lineups: pd.DataFrame, graded_legs: pd.DataFrame) -> pd.DataFrame:
    """Payout per lineup. DNPs/pushes drop the lineup down one size, like PrizePicks."""
    rows = []
    for lu in lineups.itertuples(index=False):
        legs = graded_legs[graded_legs["lineup_id"] == lu.id]
        res = legs["result"].tolist()
        payouts = {int(k): v for k, v in json.loads(lu.payouts).items()}
        if "pending" in res:
            status, ret = "pending", None
        else:
            live = [r for r in res if r in ("hit", "miss")]
            hits = live.count("hit")
            n_orig = len(res)
            if len(live) < n_orig:
                status = f"{hits}/{len(live)} (reduced)"
                # approximate: power plays pay the smaller-size power payout; we
                # don't know every reverted flex table, so flag it for manual check
                ret = None
            else:
                status = f"{hits}/{n_orig}"
                ret = lu.stake * payouts.get(hits, 0.0)
        rows.append({
            "id": lu.id, "day": legs["game_date"].min() if not legs.empty else lu.saved_at[:10],
            "saved_at": lu.saved_at, "entry": lu.entry, "payout": payout_label(payouts),
            "stake": lu.stake, "to_win": lu.stake * max_payout(payouts),
            "model_ev": lu.model_ev, "result": status, "returned": ret,
            "profit": (ret - lu.stake) if ret is not None else None,
            "legs": "  ·  ".join(
                f"{r.player} {r.side} {r.line:g} {r.stat}"
                + ("" if r.result == "pending" else f" ({r.result})")
                for r in legs.itertuples()),
        })
    return pd.DataFrame(rows)


def calibration(graded_legs: pd.DataFrame) -> pd.DataFrame:
    """Do legs the model called X% actually hit X% of the time?"""
    done = graded_legs[graded_legs["result"].isin(["hit", "miss"])].drop_duplicates(
        ["player", "stat", "line", "side", "game_date"])
    if done.empty:
        return pd.DataFrame(columns=["bucket", "legs", "predicted", "actual"])
    bins = [0, 0.55, 0.58, 0.61, 0.65, 1.0]
    labels = ["<55%", "55-58%", "58-61%", "61-65%", "65%+"]
    done = done.assign(bucket=pd.cut(done["prob"], bins=bins, labels=labels),
                       hit=(done["result"] == "hit").astype(float))
    out = done.groupby("bucket", observed=True).agg(
        legs=("hit", "size"), predicted=("prob", "mean"), actual=("hit", "mean")).reset_index()
    total = pd.DataFrame([{"bucket": "All", "legs": len(done),
                           "predicted": done["prob"].mean(), "actual": done["hit"].mean()}])
    return pd.concat([out, total], ignore_index=True)
