"""Tonight's NBA injury report, from ESPN's public injury feed.

Status handling:
  Out, Suspension  -> out: the player's own legs are skipped, and his teammates'
                      projections are adjusted for his missing minutes/production.
  Day-To-Day       -> questionable: flagged, not auto-selected, no teammate adjustment
                      (use the overrides in the app if you know he's sitting).

The feed is unofficial and can change; the app falls back to your manual overrides.
"""

from __future__ import annotations

import pandas as pd
import requests

from testudo.feeds.nba_stats import connect, name_key

URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"}
COLUMNS = ["player", "player_key", "team", "position", "status", "fantasy_status",
           "return_date", "comment", "reported", "fetched_at"]
OUT_STATUSES = {"out", "suspension", "suspended", "inactive"}
QUESTIONABLE_STATUSES = {"day-to-day", "questionable", "doubtful", "gtd"}


def fetch() -> pd.DataFrame:
    """Download the current injury report and cache it. Raises RuntimeError on failure."""
    try:
        r = requests.get(URL, headers=HEADERS, timeout=20)
        r.raise_for_status()
        df = parse(r.json())
    except Exception as exc:
        raise RuntimeError(f"Couldn't load the injury report from ESPN: {exc}") from exc
    with connect() as con:
        df.to_sql("injuries", con, if_exists="replace", index=False)
    return df


def parse(payload: dict) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC").isoformat()
    rows = []
    for team in payload.get("injuries", []) or []:
        for inj in team.get("injuries", []) or []:
            ath = inj.get("athlete") or {}
            name = ath.get("displayName")
            if not name:
                continue
            details = inj.get("details") or {}
            rows.append({
                "player": name,
                "player_key": name_key(name),
                "team": (ath.get("team") or {}).get("abbreviation"),
                "position": (ath.get("position") or {}).get("abbreviation"),
                "status": inj.get("status") or "",
                "fantasy_status": (details.get("fantasyStatus") or {}).get("abbreviation", ""),
                "return_date": details.get("returnDate"),
                "comment": inj.get("shortComment") or "",
                "reported": (inj.get("date") or "")[:10],
                "fetched_at": now,
            })
    return pd.DataFrame(rows, columns=COLUMNS)


def load_cached() -> pd.DataFrame:
    try:
        with connect() as con:
            return pd.read_sql("SELECT * FROM injuries", con)
    except Exception:
        return pd.DataFrame(columns=COLUMNS)


def classify(status: str) -> str:
    s = (status or "").strip().lower()
    if s in OUT_STATUSES:
        return "out"
    if s in QUESTIONABLE_STATUSES:
        return "questionable"
    return "other"


def status_map(report: pd.DataFrame, force_out=(), force_playing=()) -> dict[str, str]:
    """{player_key: 'out' | 'questionable'} after applying manual overrides."""
    out: dict[str, str] = {}
    for r in report.itertuples(index=False):
        c = classify(r.status)
        if c in ("out", "questionable"):
            out[r.player_key] = c
    for name in force_out:
        out[name_key(name)] = "out"
    for name in force_playing:
        out.pop(name_key(name), None)
    return out


# ESPN uses a few different abbreviations from NBA.com
ESPN_TO_NBA = {"GS": "GSW", "NO": "NOP", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "NY": "NYK",
               "PHO": "PHX", "BRK": "BKN", "CHO": "CHA"}
TEAM_NAMES = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets", "CHA": "Charlotte Hornets",
    "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks",
    "DEN": "Denver Nuggets", "DET": "Detroit Pistons", "GSW": "Golden State Warriors",
    "HOU": "Houston Rockets", "IND": "Indiana Pacers", "LAC": "LA Clippers", "LAL": "Los Angeles Lakers",
    "MEM": "Memphis Grizzlies", "MIA": "Miami Heat", "MIL": "Milwaukee Bucks",
    "MIN": "Minnesota Timberwolves", "NOP": "New Orleans Pelicans", "NYK": "New York Knicks",
    "OKC": "Oklahoma City Thunder", "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers",
    "PHX": "Phoenix Suns", "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings",
    "SAS": "San Antonio Spurs", "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards",
}


def nba_team(espn_abbr: str | None) -> str:
    a = (espn_abbr or "").upper()
    return ESPN_TO_NBA.get(a, a)


def with_season_stats(report: pd.DataFrame, logs: pd.DataFrame) -> pd.DataFrame:
    """Injury report plus each player's averages this season and his last game."""
    if report.empty:
        return report.assign(team_nba=[], gp=[], last_game=[])
    cur = logs[logs["SEASON_YEAR"] == logs["SEASON_YEAR"].max()].copy()
    for c in ("MIN", "PTS", "REB", "AST", "FG3M", "STL", "BLK"):
        cur[c] = pd.to_numeric(cur[c], errors="coerce").fillna(0)
    played = cur[cur["MIN"] > 0]
    avg = played.groupby("NAME_KEY")[["MIN", "PTS", "REB", "AST", "FG3M", "STL", "BLK"]].mean()
    gp = played.groupby("NAME_KEY").size().rename("gp")
    last = played.groupby("NAME_KEY")["GAME_DATE"].max().rename("last_game")
    latest_team = (logs.sort_values("GAME_DATE").groupby("NAME_KEY")["TEAM_ABBREVIATION"].last()
                   .rename("team_logs"))
    out = report.join(avg, on="player_key").join(gp, on="player_key") \
                .join(last, on="player_key").join(latest_team, on="player_key")
    # ESPN's roster is current (a traded player who hasn't played for his new team yet
    # still shows his old team in the box scores), so prefer it
    out["team_nba"] = out["team"].map(nba_team)
    out["team_nba"] = out["team_nba"].where(out["team_nba"].astype(bool), out["team_logs"])
    out["kind"] = out["status"].map(classify)
    return out.drop(columns=["team_logs"])


def current_teams(report: pd.DataFrame) -> dict[str, str]:
    """{player_key: NBA team} from the injury report."""
    return {k: nba_team(t) for k, t in zip(report["player_key"], report["team"]) if t}
