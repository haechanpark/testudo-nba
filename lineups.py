"""Expected value of PrizePicks entries and a lineup builder."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


def hits_distribution(probs) -> np.ndarray:
    """P(exactly k legs hit) for k = 0..n, legs assumed independent."""
    dist = np.array([1.0])
    for p in probs:
        dist = np.append(dist * (1 - p), 0) + np.append(0, dist * p)
    return dist


def entry_ev(probs, payouts: dict[int, float]) -> tuple[float, float]:
    """Return (expected return per $1, chance of getting paid anything)."""
    dist = hits_distribution(probs)
    ev = sum(dist[k] * m for k, m in payouts.items() if k < len(dist))
    p_paid = sum(dist[k] for k in payouts if k < len(dist))
    return float(ev), float(p_paid)


def breakeven_prob(payouts: dict[int, float], n: int) -> float:
    """Per-leg probability where the entry breaks even (all legs equal)."""
    lo, hi = 0.3, 0.9
    for _ in range(60):
        mid = (lo + hi) / 2
        if entry_ev([mid] * n, payouts)[0] < 1:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@dataclass
class Lineup:
    legs: pd.DataFrame
    ev: float
    p_paid: float
    p_all: float


def build_lineups(legs: pd.DataFrame, n_picks: int, payouts: dict[int, float],
                  n_lineups: int = 10, pool_size: int = 14, max_exposure: float = 0.5,
                  max_per_game: int = 2, min_new_legs: int = 2,
                  min_ev: float = 1.0) -> tuple[list[Lineup], dict]:
    """Pick up to n_lineups positive-EV lineups.

    pool_size     how many of the best legs to combine
    max_exposure  max share of lineups any single leg can appear in
    max_per_game  max legs from the same game (legs in one game are correlated)
    min_new_legs  each lineup must differ from every chosen one by this many legs
    """
    pool = legs.dropna(subset=["prob"]).copy()
    # PrizePicks: one pick per player per lineup. Keep each player's best leg.
    pool = pool.sort_values("prob", ascending=False).drop_duplicates("player")
    pool = pool.head(pool_size).reset_index(drop=True)
    report = {"pool": len(pool), "positive": 0, "blocked_exposure": 0,
              "blocked_similar": 0, "cap": 0}
    if len(pool) < n_picks:
        return [], report

    probs = pool["prob"].to_numpy()
    teams = pool["team"].fillna("").to_numpy()
    games = (pool["game_date"].astype(str) + "|" + pool.get("opponent", pd.Series("", index=pool.index)).fillna("").astype(str)).to_numpy()
    game_key = [_game_key(t, g) for t, g in zip(teams, games)]

    candidates = []
    for combo in itertools.combinations(range(len(pool)), n_picks):
        if len({teams[i] for i in combo}) < 2:
            continue  # PrizePicks requires at least two teams
        if max_per_game and _max_same(game_key[i] for i in combo) > max_per_game:
            continue
        ev, p_paid = entry_ev(probs[list(combo)], payouts)
        if ev >= min_ev:
            candidates.append((ev, p_paid, combo))
    candidates.sort(reverse=True)

    report["positive"] = len(candidates)
    cap = max(1, math.ceil(n_lineups * max_exposure))
    report["cap"] = cap
    usage = np.zeros(len(pool), dtype=int)
    chosen: list[tuple] = []
    for ev, p_paid, combo in candidates:
        if len(chosen) >= n_lineups:
            break
        if any(usage[i] >= cap for i in combo):
            report["blocked_exposure"] += 1
            continue
        if any(len(set(combo) - set(c)) < min_new_legs for _, _, c in chosen):
            report["blocked_similar"] += 1
            continue
        chosen.append((ev, p_paid, combo))
        usage[list(combo)] += 1

    return [
        Lineup(legs=pool.iloc[list(c)].reset_index(drop=True), ev=ev, p_paid=pp,
               p_all=float(np.prod(probs[list(c)])))
        for ev, pp, c in chosen
    ], report


def shortfall_reason(report: dict, built: int, wanted: int, n_picks: int) -> str:
    """Plain-English reason the builder made fewer lineups than asked."""
    if report["pool"] < n_picks:
        return f"Only {report['pool']} players selected; a {n_picks}-pick lineup needs {n_picks}."
    if report["positive"] == 0:
        return "No combination of the selected legs has a positive expected return for this entry type."
    if report["positive"] <= built:
        return f"Only {report['positive']} combinations have a positive expected return."
    slots, room = wanted * n_picks, report["pool"] * report["cap"]
    parts = []
    if report["blocked_exposure"]:
        parts.append(
            f"each leg can be in at most {report['cap']} lineups (Max share per leg). "
            f"{wanted} lineups × {n_picks} picks = {slots} leg slots, but "
            f"{report['pool']} legs × {report['cap']} = {room}, and the best legs fill "
            "their slots first")
    if report["blocked_similar"]:
        parts.append("the rest were too similar to lineups already chosen "
                     "(Min different legs)")
    fix = ("Select more legs, raise Max share per leg, lower Min different legs, "
           "or use fewer picks per lineup.")
    return "Limited because " + "; ".join(parts) + ". " + fix


def _game_key(team: str, game: str) -> str:
    # opponent text looks like "LAL" or "vs BOS"/"@ BOS": pair the two teams if possible
    date, opp = game.split("|", 1)
    opp = opp.replace("vs", "").replace("@", "").strip()
    pair = "-".join(sorted(x for x in (team, opp) if x)) or team
    return f"{date}|{pair}" if opp else f"{date}|{team}"


def _max_same(keys) -> int:
    counts: dict[str, int] = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    return max(counts.values()) if counts else 0


def compare_entry_types(probs, power: dict, flex: dict) -> pd.DataFrame:
    """EV of each entry type using the best legs available (top n probabilities)."""
    probs = sorted(probs, reverse=True)
    rows = []
    for kind, table in (("Power", power), ("Flex", flex)):
        for n, payouts in sorted(table.items()):
            if len(probs) < n:
                continue
            ev, p_paid = entry_ev(probs[:n], payouts)
            rows.append({
                "entry": f"{n}-pick {kind}",
                "expected return": ev - 1,
                "chance paid": p_paid,
                "break-even per leg": breakeven_prob(payouts, n),
            })
    return pd.DataFrame(rows).sort_values("expected return", ascending=False)
