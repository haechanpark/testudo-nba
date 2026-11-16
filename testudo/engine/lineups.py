"""Expected value of PrizePicks entries and a lineup builder."""

from __future__ import annotations

import itertools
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
                  n_lineups: int = 10, pool_size: int = 30, max_per_player: int = 3,
                  max_per_game: int = 2, min_new_legs: int = 2,
                  min_ev: float | None = 1.0,
                  favor_strong: bool = True,
                  objective: str = "ev") -> tuple[list[Lineup], dict]:
    """Build up to n_lineups positive-EV lineups, best first.

    pool_size       how many of the best legs (one per player) to draw from
    max_per_player  the most lineups any one player can appear in
    max_per_game    max legs from the same game (legs in one game are correlated)
    min_new_legs    each lineup must differ from every chosen one by this many legs
    min_ev          skip lineups whose expected return per $1 is below this
                    (None = keep the best lineups even below break-even)
    favor_strong    scale each player's limit by how strong his leg is: the best leg can
                    appear in max_per_player lineups, the weakest in one, the rest in between
    objective       "ev": highest expected return first; "paid": highest chance of getting
                    paid anything first (among lineups that pass min_ev)

    Each lineup is the best valid combination of the strongest players who haven't
    hit their limit yet, so usage spreads across the pool as players fill up.
    """
    pool = legs.dropna(subset=["prob"]).copy()
    # PrizePicks: one pick per player per lineup. Keep each player's best leg.
    pool = pool.sort_values("prob", ascending=False).drop_duplicates("player")
    pool = pool.head(pool_size).reset_index(drop=True)
    report = {"pool": len(pool), "cap": max_per_player, "stopped": None}
    if len(pool) < n_picks:
        report["stopped"] = "pool"
        return [], report

    probs = pool["prob"].to_numpy()
    teams = pool["team"].fillna("").to_numpy()
    opp = pool["opponent"] if "opponent" in pool else pd.Series("", index=pool.index)
    games = (pool["game_date"].astype(str) + "|" + opp.fillna("").astype(str)).to_numpy()
    game_key = [_game_key(t, g) for t, g in zip(teams, games)]

    caps = leg_caps(probs, max_per_player) if favor_strong else \
        np.full(len(pool), max_per_player)
    report["caps"] = dict(zip(pool["player"], caps))
    usage = np.zeros(len(pool), dtype=int)
    chosen: list[tuple] = []
    while len(chosen) < n_lineups:
        avail = [i for i in range(len(pool)) if usage[i] < caps[i]]
        if len(avail) < n_picks:
            report["stopped"] = "players"
            break
        pick, why = None, "ev"
        # search the strongest available legs first; widen if nothing valid is found
        for width in (n_picks + 6, n_picks + 10, n_picks + 14):
            top = avail[:width]
            best = None
            for combo in itertools.combinations(top, n_picks):
                if len({teams[i] for i in combo}) < 2:
                    continue  # PrizePicks requires at least two teams
                if max_per_game and _max_same(game_key[i] for i in combo) > max_per_game:
                    continue
                if any(len(set(combo) - set(c)) < min_new_legs for _, _, c in chosen):
                    why = "similar"
                    continue
                ev, p_paid = entry_ev(probs[list(combo)], payouts)
                score = (p_paid, ev) if objective == "paid" else (ev, p_paid)
                if (min_ev is None or ev >= min_ev) and (best is None or score > best[0]):
                    best = (score, ev, p_paid, combo)
            if best:
                pick = best[1:]
                break
            if width >= len(avail):
                break
        if pick is None:
            report["stopped"] = why
            break
        chosen.append(pick)
        usage[list(pick[2])] += 1

    report["usage"] = dict(zip(pool["player"], usage))
    return [
        Lineup(legs=pool.iloc[list(c)].reset_index(drop=True), ev=ev, p_paid=pp,
               p_all=float(np.prod(probs[list(c)])))
        for ev, pp, c in chosen
    ], report


def leg_caps(probs, max_per_player: int) -> np.ndarray:
    """Lineup limit per leg, scaled by strength: the strongest leg gets max_per_player,
    the weakest gets 1, the rest in between in proportion to their probability."""
    probs = np.asarray(probs, dtype=float)
    if len(probs) == 0 or max_per_player <= 1:
        return np.ones(len(probs), dtype=int)
    lo, hi = probs.min(), probs.max()
    if hi - lo < 1e-9:
        return np.full(len(probs), max_per_player, dtype=int)
    w = (probs - lo) / (hi - lo)
    return np.maximum(1, np.rint(1 + (max_per_player - 1) * w)).astype(int)


def shortfall_reason(report: dict, built: int, wanted: int, n_picks: int) -> str:
    """Plain-English reason the builder made fewer lineups than asked."""
    pool, cap = report["pool"], report["cap"]
    slots = wanted * n_picks
    room = int(sum(report.get("caps", {}).values())) or pool * cap
    if report["stopped"] == "pool":
        return f"Only {pool} players selected; a {n_picks}-pick lineup needs {n_picks}."
    if report["stopped"] == "players" or room < slots:
        need = -(-slots // cap)
        return ("Ran out of players under the per-player limit. "
                f"{wanted} lineups × {n_picks} picks need {slots} player slots, but "
                f"your {pool} players have room for {room} (stronger legs can be used more "
                f"often, weaker ones less). Select more legs (about {need} players), raise Max "
                "lineups per player, turn off Favor stronger legs, or use fewer picks.")
    if report["stopped"] == "similar":
        return ("The remaining combinations were too similar to lineups already chosen. "
                "Lower Min different legs, select more legs, or raise Max lineups per player.")
    return ("The remaining combinations don't reach break-even: the legs aren't rated high "
            "enough for this entry type. Try Flex or a different size, select stronger legs, "
            "or tick **Show lineups below break-even** to see the best of them anyway.")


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


def payout_label(payouts: dict) -> str:
    """'37.5x' for Power; '6/6 25x · 5/6 2x · 4/6 0.4x' for Flex."""
    items = sorted(((int(k), float(v)) for k, v in payouts.items()), reverse=True)
    if len(items) == 1:
        return f"{items[0][1]:g}x"
    n = items[0][0]
    return " · ".join(f"{k}/{n} {m:g}x" for k, m in items)


def max_payout(payouts: dict) -> float:
    return max(float(v) for v in payouts.values())
