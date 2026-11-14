"""Settings shared across the app. Edit payouts here if PrizePicks changes them
(you can also override them for a session in the app's sidebar)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "nba.db"

# Standard PrizePicks Player Pick payouts (multiplier of entry fee), from PrizePicks'
# official chart, last updated Sept. 18, 2026. They can vary by state and change over
# time: check your entry screen. Demons, goblins and correlated picks pay differently.
POWER_PAYOUTS = {
    2: {2: 3.0},
    3: {3: 6.0},
    4: {4: 10.0},
    5: {5: 20.0},
    6: {6: 37.5},
}
FLEX_PAYOUTS = {
    2: {2: 2.0, 1: 0.5},
    3: {3: 3.0, 2: 1.0},
    4: {4: 6.0, 3: 1.5},
    5: {5: 10.0, 4: 2.0, 3: 0.4},
    6: {6: 25.0, 5: 2.0, 4: 0.4},
}

# PrizePicks stat names -> how to compute them from an NBA box score.
# Each value is a dict of {box score column: weight}.
STAT_MAP = {
    "Points": {"PTS": 1},
    "Rebounds": {"REB": 1},
    "Assists": {"AST": 1},
    "Pts+Rebs+Asts": {"PTS": 1, "REB": 1, "AST": 1},
    "Pts+Rebs": {"PTS": 1, "REB": 1},
    "Pts+Asts": {"PTS": 1, "AST": 1},
    "Rebs+Asts": {"REB": 1, "AST": 1},
    "3-PT Made": {"FG3M": 1},
    "3-PT Attempted": {"FG3A": 1},
    "Blocked Shots": {"BLK": 1},
    "Steals": {"STL": 1},
    "Blks+Stls": {"BLK": 1, "STL": 1},
    "Turnovers": {"TOV": 1},
    "Free Throws Made": {"FTM": 1},
    "Free Throws Attempted": {"FTA": 1},
    "FG Made": {"FGM": 1},
    "FG Attempted": {"FGA": 1},
    "Offensive Rebounds": {"OREB": 1},
    "Defensive Rebounds": {"DREB": 1},
    "Personal Fouls": {"PF": 1},
    # PrizePicks NBA fantasy scoring
    "Fantasy Score": {"PTS": 1, "REB": 1.2, "AST": 1.5, "BLK": 3, "STL": 3, "TOV": -1},
}

# Stats that are low, lumpy counts: modelled with a count distribution
# (negative binomial) instead of a bell curve.
COUNT_STATS = {
    "3-PT Made", "Blocked Shots", "Steals", "Blks+Stls", "Turnovers",
    "Free Throws Made", "Offensive Rebounds", "Personal Fouls",
}

# Model defaults (all adjustable in the sidebar)
HALF_LIFE_GAMES = 12      # recency weighting for per-minute production
MINUTES_HALF_LIFE = 5     # minutes react faster to role changes
MIN_GAMES = 8             # skip players with fewer games than this
PREV_SEASON_WEIGHT = 0.25 # last season's games count 1/4 as much (roles change)
LINE_WEIGHT = 0.50        # blend the projection halfway toward the PrizePicks line
SHRINK = 0.20             # then pull probabilities 20% back toward 50%
BOOK_WEIGHT = 0.70        # when sportsbook odds exist: 70% books, 30% model
