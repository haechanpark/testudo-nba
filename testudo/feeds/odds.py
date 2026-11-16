"""Sportsbook player-prop odds from The Odds API (the-odds-api.com).

Each sportsbook's over/under prices are converted to fair probabilities (the book's
built-in margin, the "vig", removed). Those are what the model blends in.

Credits: listing games is free; each game's odds cost 1 credit per stat type
(market) for the US region. The free plan has 500 credits a month.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from testudo.config import DATA_DIR
from testudo.feeds.nba_stats import connect, name_key

BASE = "https://api.the-odds-api.com/v4/sports/basketball_nba"
KEY_FILE = DATA_DIR / "odds_api_key.txt"

# PrizePicks stat -> The Odds API market key
MARKETS = {
    "Points": "player_points",
    "Rebounds": "player_rebounds",
    "Assists": "player_assists",
    "Pts+Rebs+Asts": "player_points_rebounds_assists",
    "3-PT Made": "player_threes",
    "Pts+Rebs": "player_points_rebounds",
    "Pts+Asts": "player_points_assists",
    "Rebs+Asts": "player_rebounds_assists",
    "Blocked Shots": "player_blocks",
    "Steals": "player_steals",
    "Blks+Stls": "player_blocks_steals",
    "Turnovers": "player_turnovers",
}
STAT_FOR_MARKET = {v: k for k, v in MARKETS.items()}
# three markets keep a nightly fetch to ~25 credits, so the free plan (500/month) lasts
# most of the month
DEFAULT_MARKETS = ["Points", "Rebounds", "Assists"]

ODDS_COLUMNS = ["fetched_at", "event_id", "commence_time", "game", "book", "stat",
                "player", "player_key", "point", "over_price", "under_price"]


# ---------------------------------------------------------------- API key
def load_key() -> str:
    try:
        return KEY_FILE.read_text().strip()
    except OSError:
        return ""


def save_key(key: str) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    KEY_FILE.write_text(key.strip())


# ---------------------------------------------------------------- fetching
class OddsError(RuntimeError):
    pass


def _get(url: str, params: dict) -> tuple[object, dict]:
    try:
        r = requests.get(url, params=params, timeout=25)
    except requests.RequestException as exc:
        raise OddsError(f"Couldn't reach The Odds API: {exc}") from exc
    if r.status_code == 401:
        raise OddsError("The Odds API rejected the key. Check it under Load tonight's lines → API key.")
    if r.status_code == 429:
        raise OddsError("Out of Odds API credits (or too many requests). Credits reset monthly.")
    if r.status_code >= 400:
        raise OddsError(f"The Odds API error {r.status_code}: {r.text[:300]}")
    usage = {k: r.headers.get(f"x-requests-{k}") for k in ("remaining", "used", "last")}
    return r.json(), usage


def list_games(api_key: str, dates_et: set[str]) -> list[dict]:
    """Games on the given US-Eastern dates. Free: doesn't use credits."""
    now = datetime.now(timezone.utc)
    params = {
        "apiKey": api_key,
        "commenceTimeFrom": (now - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commenceTimeTo": (now + timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    events, _ = _get(f"{BASE}/events", params)
    out = []
    for ev in events:
        day = pd.Timestamp(ev["commence_time"]).tz_convert("America/New_York").strftime("%Y-%m-%d")
        if not dates_et or day in dates_et:
            out.append(ev)
    return out


def fetch_odds(api_key: str, games: list[dict], stats: list[str], progress=None) -> dict:
    """Download prop odds for the given games and stats and cache them.
    Returns {'rows': n, 'remaining': credits left, 'skipped_markets': [...]}."""
    markets = [MARKETS[s] for s in stats if s in MARKETS]
    if not markets or not games:
        return {"rows": 0, "remaining": None, "skipped_markets": []}
    fetched_at = pd.Timestamp.now(tz="UTC").isoformat()
    rows, usage, skipped = [], {}, set()
    for i, ev in enumerate(games, 1):
        if progress:
            progress(f"Odds for {ev['away_team']} @ {ev['home_team']} ({i}/{len(games)})...")
        url = f"{BASE}/events/{ev['id']}/odds"
        base = {"apiKey": api_key, "regions": "us", "oddsFormat": "american"}
        try:
            payload, usage = _get(url, {**base, "markets": ",".join(markets)})
            payloads = [payload]
        except OddsError as exc:
            if "error 422" not in str(exc):
                raise
            # One market name was rejected: request markets one at a time instead.
            payloads = []
            for m in markets:
                try:
                    p, usage = _get(url, {**base, "markets": m})
                    payloads.append(p)
                except OddsError as exc2:
                    if "error 422" not in str(exc2):
                        raise
                    skipped.add(m)
        for p in payloads:
            rows.extend(parse_event_odds(p, fetched_at))
    df = pd.DataFrame(rows, columns=ODDS_COLUMNS)
    with connect() as con:
        df.to_sql("odds", con, if_exists="replace", index=False)
    return {"rows": len(df), "remaining": usage.get("remaining"),
            "skipped_markets": sorted(STAT_FOR_MARKET.get(m, m) for m in skipped)}


def parse_event_odds(payload: dict, fetched_at: str) -> list[dict]:
    game = f"{payload.get('away_team', '')} @ {payload.get('home_team', '')}"
    rows = []
    for book in payload.get("bookmakers", []):
        for market in book.get("markets", []):
            stat = STAT_FOR_MARKET.get(market.get("key"))
            if not stat:
                continue
            sides: dict[tuple, dict] = {}
            for o in market.get("outcomes", []):
                player, point = o.get("description"), o.get("point")
                if player is None or point is None:
                    continue
                side = str(o.get("name", "")).lower()
                sides.setdefault((player, float(point)), {})[side] = o.get("price")
            for (player, point), pr in sides.items():
                if "over" in pr and "under" in pr:   # need both sides to remove the vig
                    rows.append({
                        "fetched_at": fetched_at, "event_id": payload.get("id"),
                        "commence_time": payload.get("commence_time"), "game": game,
                        "book": book.get("key"), "stat": stat, "player": player,
                        "player_key": name_key(player), "point": point,
                        "over_price": float(pr["over"]), "under_price": float(pr["under"]),
                    })
    return rows


def load_cached_odds() -> pd.DataFrame:
    try:
        with connect() as con:
            return pd.read_sql("SELECT * FROM odds", con)
    except Exception:
        return pd.DataFrame(columns=ODDS_COLUMNS)


# ---------------------------------------------------------------- vig removal
def american_to_prob(price: float) -> float:
    """Implied probability including the book's margin."""
    return 100 / (price + 100) if price > 0 else -price / (-price + 100)


def fair_quotes(odds: pd.DataFrame) -> pd.DataFrame:
    """One row per book/player/stat/line with the vig-free P(over)."""
    if odds.empty:
        return odds.assign(p_over=[])
    io = odds["over_price"].map(american_to_prob)
    iu = odds["under_price"].map(american_to_prob)
    out = odds.copy()
    out["p_over"] = io / (io + iu)
    return out
