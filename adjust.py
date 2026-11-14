"""Adjust a player's projection when teammates are out: a two-channel model.

Fit on 577 games last season where exactly one rotation player sat, then validated on
this season. For each teammate j of a missing player X:

ROLE SIMILARITY (a measured version of "position"), from per-36 stats over both seasons,
nudged by the listed position when known (anyone listed C counts as a big):
    bigness   = z(REB/36) + 0.5 z(BLK/36) - 0.3 z(3PA/36)
    handling  = z(AST/36)
    d_j       = distance between j's and X's (bigness, handling)
    sim_j     = exp(-d_j / 3)

CHANNEL 1, MINUTES (who plays X's minutes):
    w_j    = sim_j * room_j,   room_j = clip(36 - MIN_j, 1, 36)
    dMIN_j = MIN_X * w_j / sum(w)
    every stat:  d_stat_j += dMIN_j * (j's stat per minute)

CHANNEL 2, USAGE (who takes X's shots and makes his passes):
    excess_FGA = FGA_X - sum_k dMIN_k * (k's FGA per minute)
    u_j        = (FGA_j + 0.3) ** 1.25 * sim_j          # main scorers first, any position
    dFGA_j    += excess_FGA * u_j / sum(u)
    dPTS_j    += that extra FGA * j's points per shot * 0.7   # usage-efficiency cost
    3PA, FTA, makes and turnovers follow the extra shots; assists use
    (AST_j + 0.3) ** 0.5 (ball handlers, weaker tilt). Rebounds, blocks and steals
    move through channel 1 only.

THEN: blend in this season's real with/without results (weight n / (n + 10)), adjust
only the share of the player's baseline games that X played in (no double counting),
and scale by the backtest calibration below.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import STAT_MAP
from data import name_key

BOX = ["MIN", "PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB",
       "AST", "TOV", "STL", "BLK", "PF"]
RECENT_GAMES = 10
ROLE_TAU = 3.0           # role similarity decay (fit)
USAGE_POW_FGA = 1.25     # shots go to existing shooters (fit: 1 to 1.5, both halves of 2025-26)
USAGE_POW_3PA = 1.0
USAGE_POW_FTA = 0.0
USAGE_POW_AST = 0.5
KAPPA_3PA_FTA = 0.75     # share of excess 3PA/FTA re-taken by teammates (fit)
EXTRA_SHOT_EFF = 0.7     # points per extra shot vs. the player's usual (usage-efficiency cost)
HISTORY_K = 10
HISTORY_MIN_MINUTES = 15
MAX_MINUTES = 40.0

# Calibration from the 2026-27 backtest (projections made only from earlier games).
# See README "Injury model". KEEP scales the final adjustment; RAMP ignores tiny ones.
RAMP_START, RAMP_FULL, KEEP = 0.03, 0.08, 0.40


def _pos_set(pos):
    p = str(pos or "").upper()
    return {ch for ch in p if ch in "GFC"}


@dataclass
class TeamContext:
    team: str
    game_ids: list = field(default_factory=list)
    roster: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass
class Adjustment:
    mean_delta: float = 0.0
    min_delta: float = 0.0
    reasons: list = field(default_factory=list)

    @property
    def text(self) -> str:
        return ", ".join(self.reasons)


class InjuryAdjuster:
    """Precomputes team contexts once per board; then adjusts any player/stat."""

    def __init__(self, logs: pd.DataFrame, out_keys: set[str], positions: dict | None = None,
                 injury_positions: dict | None = None, current_teams: dict | None = None):
        self.logs = logs
        self.out_keys = set(out_keys)
        self.positions = dict(positions or {})
        for k, v in (injury_positions or {}).items():
            self.positions.setdefault(k, v)
        lg = logs.copy()
        for c in BOX:
            if c in lg:
                lg[c] = pd.to_numeric(lg[c], errors="coerce").fillna(0)
        self.all = lg
        self.cur_season = lg["SEASON_YEAR"].max() if not lg.empty else None
        self.cur = lg[lg["SEASON_YEAR"] == self.cur_season]
        latest = lg.sort_values("GAME_DATE").groupby("NAME_KEY").tail(1)
        self.team_of = dict(zip(latest["NAME_KEY"], latest["TEAM_ABBREVIATION"]))
        self.team_of.update({k: v for k, v in (current_teams or {}).items() if v})
        self.games_by_key = {k: set(g) for k, g in lg.groupby("NAME_KEY")["GAME_ID"]}
        self.cur_by_key = {k: g for k, g in self.cur.groupby("NAME_KEY")}
        # league reference for role z-scores (players with real minutes)
        # every player's career totals for role stats, once (each team reuses them)
        self._prof = lg[lg["MIN"] > 0].groupby("NAME_KEY")[["MIN", "REB", "BLK", "FG3A", "AST"]].sum()
        tot = self._prof[self._prof["MIN"] >= 200]
        per36 = tot[["REB", "BLK", "FG3A", "AST"]].div(tot["MIN"], axis=0) * 36
        self.ref = {c: (per36[c].mean(), per36[c].std() or 1.0) for c in per36} if len(per36) > 20 \
            else {"REB": (6.5, 2.8), "BLK": (0.8, 0.6), "FG3A": (5.0, 3.0), "AST": (3.8, 2.5)}
        self._ctx: dict = {}
        self._chan: dict = {}
        self._cache: dict = {}
        self._hist_cache: dict = {}
        self._ov_cache: dict = {}

    # ------------------------------------------------------------ roles
    def _role(self, per36: pd.Series) -> tuple[float, float]:
        z = lambda c: (float(per36.get(c, 0)) - self.ref[c][0]) / self.ref[c][1]
        return z("REB") + 0.5 * z("BLK") - 0.3 * z("FG3A"), z("AST")

    # ------------------------------------------------------------ team context
    def context(self, team: str) -> TeamContext:
        if team in self._ctx:
            return self._ctx[team]
        tl = self.cur[self.cur["TEAM_ABBREVIATION"] == team]
        order = tl.drop_duplicates("GAME_ID").sort_values("GAME_DATE", ascending=False)
        ids = order["GAME_ID"].head(RECENT_GAMES).tolist()
        recent = tl[tl["GAME_ID"].isin(ids) & (tl["MIN"] > 0)]
        recent = recent[recent["NAME_KEY"].map(self.team_of) == team]
        n_games = max(len(ids), 1)
        sums = recent.groupby("NAME_KEY")[BOX].sum()
        games = recent.groupby("NAME_KEY").size()
        roster = (sums / n_games).add_prefix("avg_")              # DNP counts as 0
        played = sums.div(games, axis=0).add_prefix("pg_")         # per game played
        roster = roster.join(played)
        roster["games"] = games
        roster["name"] = recent.groupby("NAME_KEY")["PLAYER_NAME"].last()
        # role from every game we have (both seasons): a handful of games is too few to
        # tell a center from a wing, and roles change less than minutes do
        prof = self._prof.loc[self._prof.index.intersection(roster.index)]
        roles = {}
        for k in roster.index:
            row = prof.loc[k] if k in prof.index else pd.Series(0.0, index=prof.columns)
            per36 = row[["REB", "BLK", "FG3A", "AST"]] * 36 / max(float(row["MIN"]), 1.0)
            big, hand = self._role(per36)
            listed = _pos_set(self.positions.get(k))
            if "C" in listed:                 # listed center / F-C: count as a big
                big = max(big, 0.8)
            elif listed == {"G"}:             # pure guard
                big = min(big, -0.3)
            roles[k] = (big, hand)
        roster["big"] = [roles[k][0] for k in roster.index]
        roster["hand"] = [roles[k][1] for k in roster.index]
        roster["pos"] = [self._pos_label(k, roles[k]) for k in roster.index]
        ctx = TeamContext(team=team, game_ids=ids, roster=roster)
        self._ctx[team] = ctx
        return ctx

    def _pos_label(self, key, role) -> str:
        listed = self.positions.get(key)
        if listed:
            return listed
        big, hand = role
        return "C" if big > 1.0 else ("G" if hand > 0.4 or big < -0.6 else "F")

    def teammates_out(self, player_key: str) -> list[str]:
        team = self.team_of.get(player_key)
        if not team:
            return []
        # sorted so the "Teammates out" text lists them in the same order every time
        return sorted(k for k in self.out_keys if k != player_key and self.team_of.get(k) == team)

    # ------------------------------------------------------------ the two channels
    def channels(self, ctx: TeamContext, x: str) -> pd.DataFrame | None:
        """Per-column deltas for every active teammate if x sits (cached per team, x)."""
        key = (ctx.team, x)
        if key in self._chan:
            return self._chan[key]
        r = ctx.roster
        if x not in r.index or r.loc[x, "pg_MIN"] < 1:
            self._chan[key] = None
            return None
        active = r.drop(index=[k for k in self.out_keys if k in r.index], errors="ignore")
        if active.empty:
            self._chan[key] = None
            return None
        V = r.loc[x, [f"pg_{c}" for c in BOX]].to_numpy(float)
        V = dict(zip(BOX, V))
        d = np.hypot(active["big"] - r.loc[x, "big"], active["hand"] - r.loc[x, "hand"])
        sim = np.exp(-d / ROLE_TAU).to_numpy()
        base_min = active["avg_MIN"].to_numpy(float)

        # channel 1: minutes
        room = np.clip(36.0 - base_min, 1.0, 36.0)
        w = sim * room
        dmin = V["MIN"] * w / w.sum()
        dmin = np.minimum(dmin, np.clip(MAX_MINUTES - base_min, 0, None))
        bench = base_min < 15
        def rate(c):
            num = active[f"avg_{c}"].to_numpy(float)
            fallback = (num[bench].sum() / max(base_min[bench].sum(), 1.0)) if bench.any() else 0.0
            return np.where(base_min > 0.5, num / np.maximum(base_min, 0.5), fallback)
        out = {c: dmin * rate(c) for c in BOX if c != "MIN"}
        out["MIN"] = dmin

        # channel 2: usage
        def spread(excess, base, power, kappa=1.0, role=True):
            u = (np.clip(base, 0, None) + 0.3) ** power * (sim if role else 1.0)
            return kappa * excess * u / u.sum()
        fga = active["avg_FGA"].to_numpy(float)
        x_fga = spread(V["FGA"] - out["FGA"].sum(), fga, USAGE_POW_FGA)
        x_3pa = spread(V["FG3A"] - out["FG3A"].sum(), active["avg_FG3A"].to_numpy(float),
                       USAGE_POW_3PA, KAPPA_3PA_FTA)
        x_fta = spread(V["FTA"] - out["FTA"].sum(), active["avg_FTA"].to_numpy(float),
                       USAGE_POW_FTA, KAPPA_3PA_FTA)
        x_ast = spread(V["AST"] - out["AST"].sum(), active["avg_AST"].to_numpy(float),
                       USAGE_POW_AST, 1.0, role=False)
        safe = lambda a, b, lo, hi, dflt: np.clip(np.where(b > 0.5, a / np.maximum(b, 0.5), dflt), lo, hi)
        pps = safe(active["avg_PTS"].to_numpy(float), fga, 0.6, 1.6, 1.1)
        fgp = safe(active["avg_FGM"].to_numpy(float), fga, 0.3, 0.7, 0.45)
        tpp = safe(active["avg_FG3M"].to_numpy(float), active["avg_FG3A"].to_numpy(float), 0.2, 0.5, 0.35)
        ftp = safe(active["avg_FTM"].to_numpy(float), active["avg_FTA"].to_numpy(float), 0.5, 0.95, 0.75)
        tov = safe(active["avg_TOV"].to_numpy(float), fga, 0.0, 0.4, 0.12)
        out["FGA"] = out["FGA"] + x_fga
        out["PTS"] = out["PTS"] + x_fga * pps * EXTRA_SHOT_EFF
        out["FGM"] = out["FGM"] + x_fga * fgp * EXTRA_SHOT_EFF
        out["FG3A"] = out["FG3A"] + x_3pa
        out["FG3M"] = out["FG3M"] + x_3pa * tpp * EXTRA_SHOT_EFF
        out["FTA"] = out["FTA"] + x_fta
        out["FTM"] = out["FTM"] + x_fta * ftp
        out["AST"] = out["AST"] + x_ast
        out["TOV"] = out["TOV"] + x_fga * tov
        df = pd.DataFrame(out, index=active.index)
        self._chan[key] = df
        return df

    # ------------------------------------------------------------ history and overlap
    def _history(self, p: str, x: str, stat: str) -> tuple[float, float, int]:
        key = (p, x)
        if key not in self._hist_cache:
            pl, xl = self.cur_by_key.get(p), self.cur_by_key.get(x)
            masks = None
            if pl is not None and xl is not None:
                team = self.team_of.get(x)
                xg, pg = xl[xl["TEAM_ABBREVIATION"] == team], pl[pl["TEAM_ABBREVIATION"] == team]
                if not xg.empty and not pg.empty:
                    pg = pg[(pg["GAME_DATE"] >= xg["GAME_DATE"].min()) & (pg["MIN"] > 0)]
                    masks = (pg, pg["GAME_ID"].isin(set(xg["GAME_ID"])).to_numpy())
            self._hist_cache[key] = masks
        masks = self._hist_cache[key]
        if masks is None:
            return 0.0, 0.0, 0
        pg, played = masks
        n = int((~played).sum())
        if n == 0 or int(played.sum()) < 3:
            return 0.0, 0.0, 0
        vals = sum(pg[c].to_numpy(float) * wt for c, wt in STAT_MAP[stat].items())
        mins = pg["MIN"].to_numpy(float)
        return (float(vals[~played].mean() - vals[played].mean()),
                float(mins[~played].mean() - mins[played].mean()), n)

    def _overlap(self, p: str, x: str, plogs: pd.DataFrame, x_games: set, weights: np.ndarray,
                 team: str | None) -> float:
        """Share of the player's (weighted) baseline that X played in, counting only games
        on X's team: games for another team (before a trade) say nothing about X."""
        if len(plogs) == 0 or weights.sum() == 0:
            return 0.0
        # the masks depend only on which games these are (a player's most recent n), so
        # they're built once per (player, X) instead of for every stat and weighting
        key = (p, x, team, len(plogs))
        if key not in self._ov_cache:
            same = (plogs["TEAM_ABBREVIATION"] == team).to_numpy() if team \
                else np.ones(len(plogs), bool)
            played = plogs["GAME_ID"].isin(x_games).to_numpy()
            self._ov_cache[key] = (same, played)
        same, played = self._ov_cache[key]
        denom = float((weights * same).sum())
        if denom == 0:
            return 0.0
        return float((weights * played * same).sum() / denom)

    # ------------------------------------------------------------ public
    def adjust(self, player: str, plogs: pd.DataFrame, stat: str,
               stat_weights: np.ndarray, minute_weights: np.ndarray,
               base_mean: float | None = None) -> Adjustment:
        p = name_key(player)
        outs = self.teammates_out(p)
        adj = Adjustment()
        if not outs:
            return adj
        ctx = self.context(self.team_of.get(p))
        parts = []
        for x in outs:
            key = (p, x, stat)
            if key not in self._cache:
                ch = self.channels(ctx, x)
                prior_s = prior_m = 0.0
                if ch is not None and p in ch.index:
                    prior_s = float(sum(ch.loc[p, c] * wt for c, wt in STAT_MAP[stat].items()))
                    prior_m = float(ch.loc[p, "MIN"])
                x_min = ctx.roster.loc[x, "pg_MIN"] if x in ctx.roster.index else 0
                hist_s, hist_m, n = (self._history(p, x, stat) if x_min >= HISTORY_MIN_MINUTES
                                     else (0.0, 0.0, 0))
                wt = n / (n + HISTORY_K)
                self._cache[key] = ((1 - wt) * prior_s + wt * hist_s,
                                    (1 - wt) * prior_m + wt * hist_m)
            d_stat, d_min = self._cache[key]
            xg = self.games_by_key.get(x, set())
            xteam = self.team_of.get(x)
            ds = self._overlap(p, x, plogs, xg, stat_weights, xteam) * d_stat
            dm = self._overlap(p, x, plogs, xg, minute_weights, xteam) * d_min
            xname = ctx.roster.loc[x, "name"] if x in ctx.roster.index else x.title()
            xpos = ctx.roster.loc[x, "pos"] if x in ctx.roster.index else ""
            parts.append((xname, xpos, ds, dm))
        raw = sum(q[2] for q in parts)
        factor = KEEP
        if base_mean is not None and RAMP_FULL > RAMP_START:
            rel = abs(raw) / max(abs(base_mean), 1.0)
            factor = KEEP * min(max((rel - RAMP_START) / (RAMP_FULL - RAMP_START), 0.0), 1.0)
        for xname, xpos, ds, dm in parts:
            ds, dm = ds * factor, dm * factor
            adj.mean_delta += ds
            adj.min_delta += dm
            if abs(ds) >= 0.05:
                adj.reasons.append(f"{xname} ({xpos}) out {ds:+.1f}")
        return adj


def team_beneficiaries(adjuster: "InjuryAdjuster", logs: pd.DataFrame, settings, team: str,
                       stats=("Points", "Rebounds", "Assists"), top: int = 4) -> list[dict]:
    """Rotation players on a team whose projections rise most with tonight's outs."""
    from model import player_logs, project  # local import: model imports nothing from here

    ctx = adjuster.context(team)
    if ctx.roster.empty:
        return []
    rows = []
    for key, r in ctx.roster.iterrows():
        if key in adjuster.out_keys or r["pg_MIN"] < 8:
            continue
        pl = player_logs(logs, r["name"])
        rec = {"player": r["name"], "pos": r["pos"], "min_delta": 0.0}
        any_change = False
        for stat in stats:
            got = project(pl, stat, settings, with_weights=True)
            if got is None:
                continue
            proj, used, ws, wm = got
            a = adjuster.adjust(r["name"], used, stat, ws, wm, base_mean=proj.mean)
            rec[stat] = a.mean_delta
            rec["min_delta"] = max(rec["min_delta"], a.min_delta)
            any_change |= abs(a.mean_delta) >= 0.1
        if any_change and sum(rec.get(s_, 0) for s_ in stats) > 0:
            rows.append(rec)
    rows.sort(key=lambda d: -(sum(abs(d.get(s_, 0)) for s_ in stats)))
    return rows[:top]
