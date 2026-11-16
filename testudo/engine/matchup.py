"""Game context: pace, opponent matchup and blowout risk, from the box scores.

Everything here is measured from earlier games only and pulled toward "average" until a
team has played enough games (K_GAMES pseudo-games of average), because a few games of
"this defense gives up a lot of rebounds" is mostly noise.

  pace     expected possessions tonight vs. the pace of the player's own recent games
  matchup  what this opponent has allowed to the player's position group (G / F / C),
           per possession, relative to the league
  blowout  a lopsided game (by the two teams' point differentials) trims starters' minutes

Strengths were fit on 2025-26 and checked on later games (see README): pace moves stats
one-for-one, the matchup effect is applied at 25%, and starters lose about 2% per 10
points of expected margin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from testudo import config

HALF_LIFE = 20.0        # team form: a game 20 games ago counts half
K_GAMES = 8.0           # pseudo-games of "league average" mixed into every team number
PREV_SEASON = 0.25      # weight of last season's team games
PACE_BETA = 1.0
MATCHUP_BETA = 0.25
BLOWOUT_BETA = 0.02     # per 10 points of expected margin, starters only
STARTER_MINUTES = 28.0
MAX_SHIFT = 0.10        # the three effects together can't move a projection more than 10%

COLS = ["PTS", "REB", "AST", "FG3M", "FG3A", "STL", "BLK", "TOV", "FGM", "FGA", "FTM",
        "FTA", "OREB", "DREB", "PF"]


def _group(pos) -> str:
    return (pos or "F")[0] if isinstance(pos, str) and pos[:1] in "GFC" else "F"


def _latest(values: np.ndarray, seasons: np.ndarray, current, prior: float) -> float:
    """Recency-weighted mean of a team's games (oldest first), shrunk toward prior."""
    n = len(values)
    if n == 0:
        return prior
    w = 0.5 ** (np.arange(n - 1, -1, -1) / HALF_LIFE) * np.where(seasons == current, 1.0,
                                                                 PREV_SEASON)
    return float((np.sum(w * values) + K_GAMES * prior) / (w.sum() + K_GAMES))


class GameContext:
    def __init__(self, logs: pd.DataFrame, positions: dict | None = None):
        self.ok = False
        if logs is None or logs.empty:
            return
        positions = positions or {}
        lg = logs[["GAME_ID", "GAME_DATE", "SEASON_YEAR", "TEAM_ABBREVIATION", "NAME_KEY",
                   "MIN"] + COLS].copy()
        for c in ["MIN"] + COLS:
            lg[c] = pd.to_numeric(lg[c], errors="coerce").fillna(0.0)
        tg = lg.groupby(["GAME_ID", "GAME_DATE", "SEASON_YEAR", "TEAM_ABBREVIATION"],
                        as_index=False)[["MIN", "PTS", "FGA", "OREB", "TOV", "FTA"]].sum()
        tg["poss"] = tg["FGA"] - tg["OREB"] + tg["TOV"] + 0.44 * tg["FTA"]
        other = tg[["GAME_ID", "TEAM_ABBREVIATION", "poss", "PTS"]].rename(
            columns={"TEAM_ABBREVIATION": "opp", "poss": "oposs", "PTS": "oPTS"})
        tg = tg.merge(other, on="GAME_ID")
        tg = tg[tg["TEAM_ABBREVIATION"] != tg["opp"]]
        if tg.empty:
            return
        tg["pace"] = (tg["poss"] + tg["oposs"]) / 2 * 240 / tg["MIN"].clip(lower=200)
        tg["margin"] = tg["PTS"] - tg["oPTS"]
        tg = tg.sort_values(["GAME_DATE", "GAME_ID"])
        cur = tg["SEASON_YEAR"].max()
        self.league_pace = float(tg.loc[tg["SEASON_YEAR"] == cur, "pace"].mean())
        self.game_pace = dict(zip(zip(tg["GAME_ID"], tg["TEAM_ABBREVIATION"]), tg["pace"]))

        self.pace, self.net = {}, {}
        for team, g in tg.groupby("TEAM_ABBREVIATION", sort=False):
            se = g["SEASON_YEAR"].to_numpy()
            # each season's games are compared with that season's league pace
            self.pace[team] = _latest(g["pace"].to_numpy(float), se, cur, self.league_pace)
            self.net[team] = _latest(g["margin"].to_numpy(float), se, cur, 0.0)

        # what each defense allowed to each position group, per possession, vs the league
        lg["grp"] = lg["NAME_KEY"].map(lambda k: _group(positions.get(k)))
        al = lg.groupby(["GAME_ID", "TEAM_ABBREVIATION", "grp"], as_index=False)[COLS].sum()
        al = al.merge(tg[["GAME_ID", "TEAM_ABBREVIATION", "opp", "poss", "SEASON_YEAR",
                          "GAME_DATE"]], on=["GAME_ID", "TEAM_ABBREVIATION"])
        rates = al[COLS].to_numpy(float) / al[["poss"]].to_numpy(float)
        al[COLS] = rates
        league = al.groupby(["SEASON_YEAR", "grp"])[COLS].transform("mean").to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            al[COLS] = np.where(league > 0, rates / league, 1.0)
        al = al.sort_values(["GAME_DATE", "GAME_ID"])
        self.allowed = {}
        for (defense, grp), g in al.groupby(["opp", "grp"], sort=False):
            se = g["SEASON_YEAR"].to_numpy()
            vals = g[COLS].to_numpy(float)
            self.allowed[(defense, grp)] = {
                c: _latest(vals[:, j], se, cur, 1.0) for j, c in enumerate(COLS)}
        self.positions = positions
        self.ok = True

    def factor(self, player_key: str, team, opp, used: pd.DataFrame, weights: np.ndarray,
               stat: str, minutes: float, arrays=None) -> tuple[float, str]:
        """(multiplier for the projection, short explanation). 1.0 when the opponent is
        unknown (e.g. pasted lines without one)."""
        if not self.ok or not isinstance(team, str) or not isinstance(opp, str) \
                or team not in self.pace or opp not in self.pace:
            return 1.0, ""
        parts = []
        # pace: tonight's expected pace vs the pace of the games the projection is built on
        w = np.asarray(weights, float)
        gp = arrays.extra.get("game_pace") if arrays is not None else None
        if gp is None:
            gp = np.array([self.game_pace.get(k, np.nan)
                           for k in zip(used["GAME_ID"], used["TEAM_ABBREVIATION"])])
            if arrays is not None:
                arrays.extra["game_pace"] = gp
        okp = ~np.isnan(gp) & (w > 0)
        base = float(np.sum(w[okp] * gp[okp]) / w[okp].sum()) if okp.any() else self.league_pace
        expected = self.pace[team] + self.pace[opp] - self.league_pace
        d_pace = PACE_BETA * (expected / base - 1)
        parts.append(("pace", d_pace))
        # matchup: weighted by how much of this player's stat comes from each box score column
        allowed = self.allowed.get((opp, _group(self.positions.get(player_key))))
        d_match = 0.0
        if allowed:
            num = den = 0.0
            for c, wt in config.STAT_MAP[stat].items():
                if c not in allowed:
                    continue
                col = arrays.col(c) if arrays is not None else \
                    pd.to_numeric(used[c], errors="coerce").fillna(0).to_numpy()
                m = float(np.sum(w * col) / max(w.sum(), 1e-9))
                num += wt * m * (allowed[c] - 1)
                den += wt * m
            if den > 1e-6:
                d_match = MATCHUP_BETA * num / den
        parts.append(("matchup", d_match))
        # blowout: starters sit early in lopsided games
        d_blow = 0.0
        if minutes >= STARTER_MINUTES:
            d_blow = -BLOWOUT_BETA * abs(self.net[team] - self.net[opp]) / 10
        parts.append(("blowout", d_blow))
        total = float(np.clip(d_pace + d_match + d_blow, -MAX_SHIFT, MAX_SHIFT))
        text = ", ".join(f"{n} {v:+.1%}" for n, v in parts if abs(v) >= 0.005)
        return 1.0 + total, text
