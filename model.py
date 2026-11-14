"""Turn a player's game logs into P(more) / P(less) for a PrizePicks line.

Method (v1):
  1. Projected minutes = recency-weighted average of recent minutes.
  2. Each past game's stat is rescaled to the projected minutes (so a 24-minute
     blowout game doesn't drag down a 34-minute player), capped at 0.6x-1.6x.
  3. Recency-weighted mean and spread of those rescaled games give the projection.
     Last season's games are down-weighted (default 1/4) so role changes show up.
  4. The projection is blended toward the PrizePicks line (default halfway). The
     line already reflects information this model doesn't have (injuries, news,
     sharp money), so big model-vs-line gaps are usually model misses, not edges.
  5. A distribution turns mean + spread into probabilities: negative binomial for
     low, lumpy counts (threes, blocks, steals...), a normal curve otherwise.
  6. Probabilities are shrunk toward 50%, because simple models are overconfident.
  7. If sportsbook odds are loaded, each book's vig-free price is turned into the
     projection it implies (using this player's spread), the books' consensus is
     read off at the PrizePicks line, and that is blended with the model
     (default 70% books / 30% model).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize
from scipy import stats as st

import config
from config import COUNT_STATS, STAT_MAP
from data import name_key


@dataclass
class Settings:
    half_life: float = config.HALF_LIFE_GAMES
    minutes_half_life: float = config.MINUTES_HALF_LIFE
    min_games: int = config.MIN_GAMES
    shrink: float = config.SHRINK
    prev_season_weight: float = config.PREV_SEASON_WEIGHT
    line_weight: float = config.LINE_WEIGHT
    book_weight: float = config.BOOK_WEIGHT
    max_games: int = 60


def stat_values(logs: pd.DataFrame, stat: str) -> pd.Series:
    weights = STAT_MAP[stat]
    total = pd.Series(0.0, index=logs.index)
    for col, w in weights.items():
        total = total + pd.to_numeric(logs[col], errors="coerce").fillna(0) * w
    return total


def player_logs(logs: pd.DataFrame, player: str) -> pd.DataFrame:
    """A player's games, most recent first, excluding games they didn't play."""
    key = name_key(player)
    df = logs[logs["NAME_KEY"] == key].copy()
    if df.empty:
        return df
    df["MIN"] = pd.to_numeric(df["MIN"], errors="coerce").fillna(0)
    df = df[df["MIN"] > 0]
    return df.sort_values("GAME_DATE", ascending=False).reset_index(drop=True)


def _decay(n: int, half_life: float) -> np.ndarray:
    return 0.5 ** (np.arange(n) / max(half_life, 0.5))


@dataclass
class Projection:
    mean: float
    sd: float
    minutes: float
    games: int
    count_model: bool


def project(plogs: pd.DataFrame, stat: str, s: Settings,
            minutes_override: float | None = None) -> Projection | None:
    df = plogs.head(s.max_games)
    if len(df) < s.min_games:
        return None
    vals = stat_values(df, stat).to_numpy(float)
    mins = df["MIN"].to_numpy(float)
    current = (df["SEASON_YEAR"] == df["SEASON_YEAR"].iloc[0]).to_numpy()
    season_w = np.where(current, 1.0, s.prev_season_weight)

    mw = _decay(len(df), s.minutes_half_life) * season_w
    proj_min = minutes_override or float(np.sum(mw * mins) / np.sum(mw))

    # Rescale each game to the projected minutes; ignore garbage-time cameos.
    keep = mins >= 8
    if keep.sum() < s.min_games:
        return None
    ratio = np.clip(proj_min / mins[keep], 0.6, 1.6)
    scaled = vals[keep] * ratio
    w = (_decay(len(df), s.half_life) * season_w)[keep]

    mean = float(np.sum(w * scaled) / np.sum(w))
    var = float(np.sum(w * (scaled - mean) ** 2) / np.sum(w))
    n_eff = np.sum(w) ** 2 / np.sum(w ** 2)
    var = var * n_eff / max(n_eff - 1, 1)      # unbiased-ish
    var = var + var / n_eff                    # uncertainty in the mean itself
    return Projection(
        mean=mean,
        sd=math.sqrt(max(var, 1e-6)),
        minutes=proj_min,
        games=int(len(df)),
        count_model=stat in COUNT_STATS,
    )


def probabilities(p: Projection, line: float) -> tuple[float, float, float]:
    """Return (P(over), P(under), P(push)) for a line."""
    is_whole = float(line).is_integer()
    if p.count_model:
        m, v = max(p.mean, 1e-3), p.sd ** 2
        if v > m * 1.02:
            n = m * m / (v - m)
            dist = st.nbinom(n, m / v)
        else:
            dist = st.poisson(m)
        k = math.floor(line)
        p_under_or_eq = float(dist.cdf(k))
        p_push = float(dist.pmf(k)) if is_whole else 0.0
        p_over = 1 - p_under_or_eq
        p_under = p_under_or_eq - p_push
    else:
        sd = max(p.sd, 1.0)
        if is_whole:
            lo = st.norm.cdf((line - 0.5 - p.mean) / sd)
            hi = st.norm.cdf((line + 0.5 - p.mean) / sd)
            p_under, p_push, p_over = lo, hi - lo, 1 - hi
        else:
            p_under = st.norm.cdf((line - p.mean) / sd)
            p_push, p_over = 0.0, 1 - p_under
    return float(p_over), float(p_under), float(p_push)


def anchored(p: Projection, line: float, weight: float) -> Projection:
    """Blend the projection toward the line."""
    return Projection(mean=(1 - weight) * p.mean + weight * line, sd=p.sd,
                      minutes=p.minutes, games=p.games, count_model=p.count_model)


def side_probability(p: Projection, line: float, s: Settings) -> tuple[str, float, float]:
    """(best side, its probability ignoring pushes, push chance)."""
    p_over, p_under, p_push = probabilities(anchored(p, line, s.line_weight), line)
    over = shrink(p_over / max(p_over + p_under, 1e-9), s.shrink)
    return ("more", over, p_push) if over >= 0.5 else ("less", 1 - over, p_push)


def shrink(p: float, amount: float) -> float:
    return 0.5 + (p - 0.5) * (1 - amount)


# ---------------------------------------------------------------- sportsbook market
def _with_mean(base: Projection, mean: float) -> Projection:
    """Same shape as the player's projection, different average. Count stats keep
    their variance-to-mean ratio; others keep their spread."""
    if base.count_model:
        ratio = max(base.sd ** 2 / max(base.mean, 1e-3), 1.0)
        sd = math.sqrt(ratio * max(mean, 1e-3))
    else:
        sd = base.sd
    return Projection(mean=max(mean, 1e-3), sd=sd, minutes=base.minutes,
                      games=base.games, count_model=base.count_model)


def cond_over(p: Projection, line: float) -> float:
    o, u, _ = probabilities(p, line)
    return o / max(o + u, 1e-9)


def implied_mean(base: Projection, line: float, p_over: float) -> float:
    """The average that makes P(over line) equal the book's fair price."""
    p_over = min(max(p_over, 0.02), 0.98)
    f = lambda m: cond_over(_with_mean(base, m), line) - p_over
    span = 6 * max(base.sd, 1.0) + 2
    lo, hi = max(1e-3, line - span), line + span
    if f(lo) * f(hi) > 0:
        return lo if f(lo) > 0 else hi
    return optimize.brentq(f, lo, hi, xtol=1e-3)


def market_view(quotes: pd.DataFrame, base: Projection | None, line: float) -> dict | None:
    """Books' consensus P(over) at the PrizePicks line."""
    if quotes is None or quotes.empty:
        return None
    books = quotes["book"].nunique()
    book_line = float(quotes["point"].median())
    if base is None:
        same = quotes[quotes["point"] == line]
        if same.empty:
            return None
        return {"p_over": float(same["p_over"].median()), "book_line": book_line,
                "books": books, "book_proj": None}
    means = [implied_mean(base, q.point, q.p_over) for q in quotes.itertuples()]
    mkt = float(np.median(means))
    return {"p_over": cond_over(_with_mean(base, mkt), line), "book_line": book_line,
            "books": books, "book_proj": mkt}


def hit_rate(values: pd.Series, line: float, side: str) -> float | None:
    if values.empty:
        return None
    hits = values > line if side == "more" else values < line
    return float(hits.mean())


def game_date_et(start_time) -> str:
    """The NBA uses US Eastern dates for games."""
    try:
        ts = pd.Timestamp(start_time)
        if ts.tzinfo is None:
            ts = ts.tz_localize("America/New_York")
        return ts.tz_convert("America/New_York").strftime("%Y-%m-%d")
    except Exception:
        return pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")


def evaluate_lines(lines: pd.DataFrame, logs: pd.DataFrame, s: Settings,
                   quotes: pd.DataFrame | None = None) -> pd.DataFrame:
    """Score every line. One row per line, with the better side chosen.
    quotes: vig-free sportsbook quotes (odds.fair_quotes), optional."""
    out = []
    cache: dict[str, pd.DataFrame] = {}
    by_player = ({k: g for k, g in quotes.groupby(["player_key", "stat"])}
                 if quotes is not None and not quotes.empty else {})
    for row in lines.itertuples(index=False):
        rec = {
            "player": row.player, "team": row.team, "stat": row.stat, "line": row.line,
            "odds_type": row.odds_type, "opponent": getattr(row, "opponent", None),
            "game_date": game_date_et(row.start_time), "note": "",
        }
        if row.stat not in STAT_MAP:
            rec["note"] = "stat not supported"
            out.append(rec)
            continue
        if row.player not in cache:
            cache[row.player] = player_logs(logs, row.player)
        pl = cache[row.player]
        proj = None
        if pl.empty:
            rec["note"] = "player not found in game logs"
        else:
            if not rec["team"]:
                rec["team"] = pl.iloc[0]["TEAM_ABBREVIATION"]
            proj = project(pl, row.stat, s)
            if proj is None:
                rec["note"] = f"fewer than {s.min_games} games"
        mkt = market_view(by_player.get((name_key(row.player), row.stat)), proj, row.line)

        if proj is None and mkt is None:
            out.append(rec)
            continue

        model_over = None
        if proj is not None:
            m_side, m_prob, p_push = side_probability(proj, row.line, s)
            model_over = m_prob if m_side == "more" else 1 - m_prob
            rec.update({
                "player_id": int(pl.iloc[0]["PLAYER_ID"]),
                "projection": round(proj.mean, 1), "sd": round(proj.sd, 1),
                "proj_min": round(proj.minutes, 1), "games": proj.games,
                "p_push": round(p_push, 3),
            })
        if mkt is not None and model_over is not None:
            over = s.book_weight * mkt["p_over"] + (1 - s.book_weight) * model_over
        elif mkt is not None:
            over = mkt["p_over"]
            rec["note"] = "books only (not enough games for the model)"
        else:
            over = model_over
        side = "more" if over >= 0.5 else "less"
        pick = lambda p: None if p is None else (p if side == "more" else 1 - p)
        rec.update({
            "side": side,
            "prob": round(pick(over), 4),
            "p_model": None if model_over is None else round(pick(model_over), 4),
            "p_book": None if mkt is None else round(pick(mkt["p_over"]), 4),
            "book_line": None if mkt is None else mkt["book_line"],
            "books": 0 if mkt is None else mkt["books"],
        })
        if not pl.empty:
            vals = stat_values(pl, row.stat)
            rec["hit_l10"] = hit_rate(vals.head(10), row.line, side)
            rec["hit_season"] = hit_rate(
                vals[pl["SEASON_YEAR"] == pl.iloc[0]["SEASON_YEAR"]], row.line, side)
        out.append(rec)
    df = pd.DataFrame(out)
    if "prob" in df.columns:
        df = df.sort_values("prob", ascending=False, na_position="last")
    return df.reset_index(drop=True)
