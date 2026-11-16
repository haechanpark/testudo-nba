"""Save the lineups you play, grade them once game logs update, and check whether
the model's probabilities match reality (calibration)."""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from testudo.feeds.nba_stats import connect, logs_last_updated, name_key
from testudo.engine.lineups import max_payout, payout_label
from testudo.engine.model import stat_values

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
    if "odds_type" not in cols:   # goblin / demon / standard; older rows count as standard
        con.execute("ALTER TABLE lineup_legs ADD COLUMN odds_type TEXT")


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
                otype = getattr(leg, "odds_type", None)
                con.execute(
                    "INSERT INTO lineup_legs (lineup_id, player, team, stat, line, side, "
                    "prob, game_date, p_book, odds_type) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (lid, leg.player, leg.team, leg.stat, float(leg.line), leg.side,
                     float(leg.prob), leg.game_date,
                     None if p_book is None or pd.isna(p_book) else float(p_book),
                     otype if isinstance(otype, str) and otype else "standard"),
                )
    return saved, skipped


def load_history() -> tuple[pd.DataFrame, pd.DataFrame]:
    with connect() as con:
        _init(con)
        lineups = pd.read_sql("SELECT * FROM lineups", con)
        legs = pd.read_sql("SELECT * FROM lineup_legs", con)
    return lineups, legs


def day_complete(day: str, logs: pd.DataFrame, updated: str | None = None) -> bool:
    """True once every game that day is over and the downloaded stats show it.

    Games are over by 3 AM Eastern the next morning. The stats must also have been
    downloaded after that (or already include a later day): stats fetched while a
    late game was still on would otherwise make its players look like they didn't play.
    """
    if logs.empty or logs["GAME_DATE"].max() < day:
        return False
    over = pd.Timestamp(day).tz_localize("America/New_York") + pd.Timedelta(hours=27)
    if pd.Timestamp.now(tz="America/New_York") < over:
        return False
    if logs["GAME_DATE"].max() > day:
        return True
    updated = updated if updated is not None else logs_last_updated()
    if not updated:
        return False
    local = datetime.now().astimezone().tzinfo        # the time is saved in local time
    return pd.Timestamp(updated).tz_localize(local) >= over


def final_teams(logs: pd.DataFrame, day: str) -> set:
    """Teams whose game that day is over in the downloaded stats. Box scores carry a
    win/loss only once a game is final, so a team with a W or L has finished."""
    rows = logs[(logs["GAME_DATE"] == day) & logs["WL"].notna()] if "WL" in logs else logs.iloc[0:0]
    return set(rows["TEAM_ABBREVIATION"])


def grade_legs(legs: pd.DataFrame, logs: pd.DataFrame) -> pd.DataFrame:
    """Add actual, result ('hit', 'miss', 'push', 'dnp', 'pending').

    Each leg is graded as soon as its own game is final, so results fill in game by
    game as you update stats. A player with no box score counts as didn't play once
    his team's game is final (or the whole day is over); until then he's 'pending'."""
    legs = legs.copy()
    if legs.empty:
        legs["actual"], legs["result"] = [], []
        return legs
    updated = logs_last_updated()
    days = legs["game_date"].unique()
    complete = {d: day_complete(d, logs, updated) for d in days}
    finals = {d: final_teams(logs, d) for d in days}
    # rows of each (player, date), found once instead of scanning the table for every leg
    wanted = set(days)
    sub = logs[logs["GAME_DATE"].isin(wanted)]
    by_game = {k: g for k, g in sub.groupby(["NAME_KEY", "GAME_DATE"], sort=False)}
    empty = logs.iloc[0:0]
    actuals, results = [], []
    for leg in legs.itertuples(index=False):
        g = by_game.get((name_key(leg.player), leg.game_date), empty)
        if not g.empty and "WL" in g and g["WL"].isna().all() and not complete.get(leg.game_date):
            actuals.append(None)               # box score from a game still in progress
            results.append("pending")
            continue
        if g.empty:
            team_done = getattr(leg, "team", None) in finals.get(leg.game_date, set())
            actuals.append(None)
            results.append("dnp" if complete.get(leg.game_date) or team_done else "pending")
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


def reduced_payouts(entry: str, n_live: int, power: dict, flex: dict) -> dict | None:
    """Payout table after pushes/DNPs remove legs, as PrizePicks does: the entry drops
    to the same type with fewer picks (a 6-pick Power with 2 pushes pays as a 4-pick
    Power). A Flex size that doesn't exist falls back to Power of that size. Fewer
    than 2 legs left (or no table for that size) = refund."""
    if n_live < 2:
        return None
    tables = (flex, power) if "flex" in entry.lower() else (power,)
    for table in tables:
        if table and n_live in table:
            return {int(k): float(v) for k, v in table[n_live].items()}
    return None


def grade_lineups(lineups: pd.DataFrame, graded_legs: pd.DataFrame,
                  power: dict | None = None, flex: dict | None = None) -> pd.DataFrame:
    """Payout per lineup, graded the way PrizePicks settles it.

    Pushes and DNPs are removed and the entry is paid at the smaller size from the
    payout tables (power/flex, from Settings); if fewer than 2 legs remain the stake
    is refunded. A lineup is 'pending' only while one of its legs' days is unfinished.
    """
    rows = []
    for lu in lineups.itertuples(index=False):
        legs = graded_legs[graded_legs["lineup_id"] == lu.id]
        res = legs["result"].tolist()
        payouts = {int(k): v for k, v in json.loads(lu.payouts).items()}
        n_orig = len(res)
        hits = n_live = None
        if "pending" in res:
            status, ret = "pending", None
        else:
            live = [r for r in res if r in ("hit", "miss")]
            hits, n_live = live.count("hit"), len(live)
            voids = n_orig - n_live
            if voids == 0:
                status = f"{hits}/{n_orig}"
                ret = lu.stake * payouts.get(hits, 0.0)
            else:
                why = []
                for kind, label in (("push", "push"), ("dnp", "DNP")):
                    k = res.count(kind)
                    if k:
                        why.append(f"{k} {label}{'es' if label == 'push' and k > 1 else ''}"
                                   f"{'s' if label == 'DNP' and k > 1 else ''}")
                table = reduced_payouts(lu.entry, n_live, power or {}, flex or {})
                if table is None:
                    status = f"refunded ({', '.join(why)})"
                    ret = float(lu.stake)
                else:
                    kind = "Flex" if "flex" in lu.entry.lower() and flex and n_live in flex \
                        else "Power"
                    status = f"{hits}/{n_live} as {n_live}-pick {kind} ({', '.join(why)})"
                    ret = lu.stake * table.get(hits, 0.0)
        rows.append({
            "id": lu.id, "day": legs["game_date"].min() if not legs.empty else lu.saved_at[:10],
            "saved_at": lu.saved_at, "entry": lu.entry, "payout": payout_label(payouts),
            "stake": lu.stake, "to_win": lu.stake * max_payout(payouts),
            "model_ev": lu.model_ev, "result": status, "returned": ret,
            "hits": hits, "decided": n_live,
            "profit": (ret - lu.stake) if ret is not None else None,
            "legs": "  ·  ".join(
                f"{r.player} {r.side} {r.line:g} {r.stat}"
                + (f" [{r.odds_type}]" if getattr(r, "odds_type", None)
                   in ("goblin", "demon") else "")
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
