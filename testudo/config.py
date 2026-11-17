"""Settings shared across the app. Edit payouts here if PrizePicks changes them
(you can also change them on the app's Settings tab)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # the project folder (holds data/, assets/)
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

# Spread of bell-curve stats: measured from the games as they were actually played (so
# swings in minutes count), times this factor. Fit by backtest: with it, results land
# inside the model's "one standard deviation" as often as they should.
SPREAD_INFLATION = 1.08
# Results are lopsided: a few big games pull the average above the typical game, so a
# player beats his average less than half the time (46-49% in the backtest). The bell
# curve is shifted toward "less" by SKEW_SHIFT x (spread / average) standard deviations.
SKEW_SHIFT = 0.10
# Count stats (steals, threes, ...): only half of the measured extra spread beyond a plain
# Poisson count is kept. The full amount made zero-games look too likely, which overrated
# "less than 0.5" picks (backtest: said 48% over on 0.5 steals lines, actual 51.5%).
COUNT_OVERDISPERSION = 0.5

# Stats that are low, lumpy counts: modelled with a count distribution
# (negative binomial) instead of a bell curve.
COUNT_STATS = {
    "3-PT Made", "Blocked Shots", "Steals", "Blks+Stls", "Turnovers",
    "Free Throws Made", "Offensive Rebounds", "Personal Fouls",
}

# Model defaults (all adjustable in the sidebar)
HALF_LIFE_GAMES = 12      # recency weighting for per-minute production
MINUTES_HALF_LIFE = 3     # minutes react faster to role changes (backtest: 3 beats 5)
MIN_GAMES = 8             # skip players with fewer games than this
PREV_SEASON_WEIGHT = 0.25 # last season's games count 1/4 as much (roles change)
LINE_WEIGHT = 0.65        # blend the projection 65% of the way toward the PrizePicks line
SHRINK = 0.40             # then pull probabilities 40% back toward 50%
# (Both raised after the first two days of real lines, where picks rated 55%+ hit under
# 50%: the line knows more than the model. Revisit once History has a few thousand legs.)
# Changes whenever the model's math changes (not its settings); saved with History picks
# so tuning can tell versions apart.
MODEL_VERSION = "2026-11-15: line anchored to its 50/50 average"

BOOK_WEIGHT = 0.70        # when sportsbook odds exist: 70% books, 30% model
