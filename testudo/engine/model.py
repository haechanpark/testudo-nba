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
import weakref
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import special as sp   # only the special functions: scipy.stats costs ~40 MB more

from testudo import config
from testudo.config import COUNT_STATS, STAT_MAP
from testudo.feeds.nba_stats import name_key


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


def _numeric(col: pd.Series) -> np.ndarray:
    """Column as floats with missing values as 0 (box score columns are already numeric,
    so this is usually a straight copy)."""
    if pd.api.types.is_numeric_dtype(col):
        arr = col.to_numpy(dtype=float, na_value=np.nan)
    else:
        arr = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return np.nan_to_num(arr, nan=0.0)


def stat_values(logs: pd.DataFrame, stat: str) -> pd.Series:
    total = np.zeros(len(logs))
    for col, w in STAT_MAP[stat].items():
        total = total + _numeric(logs[col]) * w
    return pd.Series(total, index=logs.index)


# Row positions of each player's games, built once per logs table. Rating a board looks up
# hundreds of players; scanning all ~30,000 rows for each one was most of the cost.
# Each player's finished table is kept too, since the same player is looked up for
# several stats and again for the injury burden charts.
_GROUPS: tuple = (None, {}, {}, {})


def _player_cache(logs: pd.DataFrame) -> tuple[dict, dict]:
    global _GROUPS
    ref, rows, frames = _GROUPS[:3]
    if ref is None or ref() is not logs:
        rows, frames = logs.groupby("NAME_KEY", sort=False).indices, {}
        _GROUPS = (weakref.ref(logs), rows, frames, {})
    return rows, frames


def player_logs(logs: pd.DataFrame, player: str) -> pd.DataFrame:
    """A player's games, most recent first, excluding games they didn't play."""
    key = name_key(player)
    rows, frames = _player_cache(logs)
    if key not in frames:
        idx = rows.get(key)
        if idx is None:
            df = logs.iloc[0:0].copy()
        else:
            # decide which rows to keep and their order on two narrow columns, then pull
            # the full rows once (same result as filtering and sorting the wide table)
            pos = np.sort(idx)
            mins = pd.to_numeric(logs["MIN"].iloc[pos], errors="coerce").fillna(0).to_numpy()
            pos, mins = pos[mins > 0], mins[mins > 0]
            order = logs["GAME_DATE"].iloc[pos].reset_index(drop=True).sort_values(
                ascending=False).index.to_numpy()
            df = logs.iloc[pos[order]].reset_index(drop=True)
            df["MIN"] = mins[order]
        frames[key] = df
    return frames[key].copy()   # a copy, so callers can't change the cached table


def player_arrays(logs: pd.DataFrame, player: str, max_games: int | None):
    """A player's PlayerArrays, kept as long as this logs table is in use, so changing a
    setting or rating another stat doesn't rebuild them. Read-only: don't modify .df."""
    key = name_key(player)
    rows, frames = _player_cache(logs)
    store = _GROUPS[3]
    if (key, max_games) not in store:
        if key not in frames:
            player_logs(logs, player)
        store[(key, max_games)] = PlayerArrays(frames[key], max_games)
    return store[(key, max_games)]


def _decay(n: int, half_life: float) -> np.ndarray:
    return 0.5 ** (np.arange(n) / max(half_life, 0.5))


@dataclass
class Projection:
    mean: float
    sd: float
    minutes: float
    games: int
    count_model: bool


class PlayerArrays:
    """A player's most recent games as plain arrays, built once and shared by every stat
    projected for him. The minutes projection and the game weights are the same for all
    of a player's stats, so they're worked out once per settings instead of once per line.
    """

    def __init__(self, plogs: pd.DataFrame, max_games: int | None = None):
        self.df = plogs if max_games is None else plogs.head(max_games)
        self.n = len(self.df)
        self._cols: dict = {}
        self._stats: dict = {}
        self._base: dict = {}
        self.extra: dict = {}           # scratch space for other modules (e.g. game pace)

    def col(self, name: str) -> np.ndarray:
        if name not in self._cols:
            self._cols[name] = _numeric(self.df[name])
        return self._cols[name]

    def stat(self, stat: str) -> np.ndarray:
        if stat not in self._stats:
            total = np.zeros(self.n)
            for c, w in STAT_MAP[stat].items():
                total = total + self.col(c) * w
            self._stats[stat] = total
        return self._stats[stat]

    def base(self, s: Settings, minutes_override: float | None):
        """Everything that doesn't depend on the stat, or None if there are too few games."""
        key = (s.half_life, s.minutes_half_life, s.prev_season_weight, s.min_games,
               minutes_override)
        if key not in self._base:
            if len(self._base) >= 6:          # a few recent settings are plenty
                self._base.clear()
            self._base[key] = self._build(s, minutes_override)
        return self._base[key]

    def _build(self, s: Settings, minutes_override):
        df = self.df
        if self.n < s.min_games:
            return None
        mins = df["MIN"].to_numpy(float)
        current = (df["SEASON_YEAR"] == df["SEASON_YEAR"].iloc[0]).to_numpy()
        season_w = np.where(current, 1.0, s.prev_season_weight)
        mw = _decay(self.n, s.minutes_half_life) * season_w
        proj_min = minutes_override or float(np.sum(mw * mins) / np.sum(mw))
        keep = mins >= 8       # ignore garbage-time cameos
        if keep.sum() < s.min_games:
            return None
        ratio = np.clip(proj_min / mins[keep], 0.6, 1.6)
        decay = _decay(self.n, s.half_life) * season_w
        w = decay[keep]
        n_eff = np.sum(w) ** 2 / np.sum(w ** 2)
        return {"mw": mw, "proj_min": proj_min, "keep": keep, "ratio": ratio, "w": w,
                "n_eff": n_eff, "w_full": decay * keep}


def project(plogs: pd.DataFrame, stat: str, s: Settings,
            minutes_override: float | None = None, with_weights: bool = False,
            arrays: PlayerArrays | None = None):
    """Projection for one stat. with_weights=True also returns (rows used,
    production weights, minutes weights) for the injury adjustment. Pass the player's
    PlayerArrays (built from plogs.head(s.max_games)) to reuse work across stats."""
    if arrays is None:
        arrays = PlayerArrays(plogs, s.max_games)
    b = arrays.base(s, minutes_override)
    if b is None:
        return None
    df = arrays.df
    vals = arrays.stat(stat)
    mw, proj_min, keep, ratio, w = b["mw"], b["proj_min"], b["keep"], b["ratio"], b["w"]
    # Rescale each game to the projected minutes.
    scaled = vals[keep] * ratio

    mean = float(np.sum(w * scaled) / np.sum(w))
    count_model = stat in COUNT_STATS
    if count_model or not config.SPREAD_INFLATION:
        spread_of, center, infl = scaled, mean, 1.0
    else:
        # Bell-curve stats: spread of the games as actually played. Scaling every game to
        # the same minutes hides how much minutes themselves swing, which made the model
        # too sure of itself (results varied 20-50% more than it expected).
        spread_of = vals[keep]
        center = float(np.sum(w * spread_of) / np.sum(w))
        infl = config.SPREAD_INFLATION
    var = float(np.sum(w * (spread_of - center) ** 2) / np.sum(w))
    n_eff = b["n_eff"]
    var = var * n_eff / max(n_eff - 1, 1)      # unbiased-ish
    var = var + var / n_eff                    # uncertainty in the mean itself
    var *= infl ** 2
    proj = Projection(
        mean=mean,
        sd=math.sqrt(max(var, 1e-6)),
        minutes=proj_min,
        games=int(len(df)),
        count_model=count_model,
    )
    if with_weights:
        return proj, df, b["w_full"], mw
    return proj


def apply_adjustment(p: Projection, mean_delta: float, min_delta: float) -> Projection:
    """Shift a projection for teammates being out; spread grows with the average."""
    new_mean = max(p.mean + mean_delta, 0.05)
    ratio = math.sqrt(new_mean / max(p.mean, 0.05))
    return Projection(mean=new_mean, sd=p.sd * min(max(ratio, 0.8), 1.3),
                      minutes=min(p.minutes + min_delta, 42.0), games=p.games,
                      count_model=p.count_model)


def apply_factor(p: Projection, factor: float) -> Projection:
    """Scale a projection for pace / matchup / blowout risk; the spread scales with it."""
    if abs(factor - 1.0) < 1e-9:
        return p
    return Projection(mean=max(p.mean * factor, 0.05), sd=p.sd * factor, minutes=p.minutes,
                      games=p.games, count_model=p.count_model)


def _nbinom(k: int, n: float, p: float) -> tuple[float, float]:
    """Negative binomial (P(X <= k), P(X = k)) with size n and success chance p."""
    if k < 0:
        return 0.0, 0.0
    cdf = float(sp.betainc(n, k + 1, p))
    log_pmf = (sp.gammaln(n + k) - sp.gammaln(k + 1) - sp.gammaln(n)
               + n * math.log(p) + k * math.log1p(-p))
    return cdf, float(math.exp(log_pmf))


def _poisson(k: int, mu: float) -> tuple[float, float]:
    """Poisson (P(X <= k), P(X = k)) with mean mu."""
    if k < 0:
        return 0.0, 0.0
    return float(sp.pdtr(k, mu)), float(math.exp(sp.xlogy(k, mu) - sp.gammaln(k + 1) - mu))


def probabilities(p: Projection, line: float) -> tuple[float, float, float]:
    """Return (P(over), P(under), P(push)) for a line."""
    is_whole = float(line).is_integer()
    if p.count_model:
        m, v = max(p.mean, 1e-3), p.sd ** 2
        v = m + (v - m) * config.COUNT_OVERDISPERSION if v > m else v
        k = math.floor(line)
        if v > m * 1.02:
            p_under_or_eq, pmf = _nbinom(k, m * m / (v - m), m / v)
        else:
            p_under_or_eq, pmf = _poisson(k, m)
        p_push = pmf if is_whole else 0.0
        p_over = 1 - p_under_or_eq
        p_under = p_under_or_eq - p_push
    else:
        sd = max(p.sd, 1.0)
        # lopsided results: the typical game sits a little below the average
        skew = config.SKEW_SHIFT * min(sd / max(p.mean, 0.3), 1.5)
        if is_whole:
            lo = float(sp.ndtr((line - 0.5 - p.mean) / sd + skew))
            hi = float(sp.ndtr((line + 0.5 - p.mean) / sd + skew))
            p_under, p_push, p_over = lo, hi - lo, 1 - hi
        else:
            p_under = float(sp.ndtr((line - p.mean) / sd + skew))
            p_push, p_over = 0.0, 1 - p_under
    return float(p_over), float(p_under), float(p_push)


def fair_mean(p: Projection, line: float) -> float:
    """The average at which this player's curve makes the line an exact 50/50.
    A line is a 50/50 point, not an average: for lopsided stats (most games low, a few
    big ones) the matching average sits above the line, so that is what we pull toward."""
    if not p.count_model:
        # P(under) = Phi((L - m)/sd + skew) = 1/2  ->  m = L + skew * sd (whole lines too,
        # since the push window is symmetric around L)
        sd = max(p.sd, 1.0)
        return line + config.SKEW_SHIFT * min(sd / max(p.mean, 0.3), 1.5) * sd
    f = lambda m: cond_over(Projection(m, p.sd, p.minutes, p.games, True), line) - 0.5
    lo, hi = 1e-3, line + 6 * max(p.sd, 1.0) + 2
    if f(lo) * f(hi) > 0:
        return lo if f(lo) > 0 else hi
    from scipy import optimize
    return optimize.brentq(f, lo, hi, xtol=1e-4)


def anchored(p: Projection, line: float, weight: float) -> Projection:
    """Blend the projection toward the average that makes the line a 50/50."""
    target = fair_mean(p, line)
    return Projection(mean=(1 - weight) * p.mean + weight * target, sd=p.sd,
                      minutes=p.minutes, games=p.games, count_model=p.count_model)


def side_probability(p: Projection, line: float, s: Settings,
                     anchor_line: float | None = None) -> tuple[str, float, float]:
    """(best side, its probability ignoring pushes, push chance).
    anchor_line: the 50/50 line to pull toward. Goblin and demon lines are set off the
    50/50 point on purpose, so they pass the same player's standard line here."""
    a = line if anchor_line is None else anchor_line
    p_over, p_under, p_push = probabilities(anchored(p, a, s.line_weight), line)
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
    from scipy import optimize   # loaded only when sportsbook odds are in use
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


def hit_rate(values, line: float, side: str) -> float | None:
    if len(values) == 0:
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
                   quotes: pd.DataFrame | None = None, status: dict | None = None,
                   adjuster=None, context=None) -> pd.DataFrame:
    """Score every line. One row per line, with the better side chosen.
    quotes:   vig-free sportsbook quotes (odds.fair_quotes), optional.
    status:   {player_key: 'out' | 'questionable'} from the injury report, optional.
    adjuster: adjust.InjuryAdjuster for teammates who are out, optional.
    context:  matchup.GameContext for pace / opponent / blowout risk, optional."""
    status = status or {}
    std_rows = lines[lines["odds_type"] == "standard"] if "odds_type" in lines else lines.iloc[:0]
    standard = dict(zip(zip(std_rows["player"], std_rows["stat"]), std_rows["line"]))
    out = []
    cache: dict[str, pd.DataFrame] = {}
    recent: dict[str, PlayerArrays] = {}     # last max_games games, for projections
    career: dict[str, PlayerArrays] = {}     # every game, for the hit-rate columns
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
        inj = status.get(name_key(row.player))
        if inj == "out":
            rec["note"] = "OUT on the injury report"
            rec["injury"] = "OUT"
            out.append(rec)
            continue
        rec["injury"] = "GTD" if inj == "questionable" else ""
        if row.player not in cache:
            cache[row.player] = player_logs(logs, row.player)
        pl = cache[row.player]
        proj = None
        if pl.empty:
            rec["note"] = "player not found in game logs"
        else:
            if not rec["team"]:
                rec["team"] = pl.iloc[0]["TEAM_ABBREVIATION"]
            if row.player not in recent:
                recent[row.player] = player_arrays(logs, row.player, s.max_games)
            arrays = recent[row.player]
            got = project(pl, row.stat, s, with_weights=True, arrays=arrays)
            if got is None:
                rec["note"] = f"fewer than {s.min_games} games"
            else:
                proj, used, w_stat, w_min = got
                if adjuster is not None:
                    adj = adjuster.adjust(row.player, used, row.stat, w_stat, w_min,
                                          base_mean=proj.mean)
                    if adj.mean_delta or adj.min_delta:
                        proj = apply_adjustment(proj, adj.mean_delta, adj.min_delta)
                    rec["inj_adj"] = round(adj.mean_delta, 1) if adj.reasons else None
                    rec["inj_note"] = adj.text
                if context is not None:
                    f, why = context.factor(name_key(row.player), rec["team"], rec["opponent"],
                                            used, w_stat, row.stat, proj.minutes, arrays=arrays)
                    shift = round(proj.mean * (f - 1), 1)
                    rec["game_adj"] = shift if why and abs(shift) >= 0.05 else None
                    rec["game_note"] = why
                    proj = apply_factor(proj, f)
        mkt = market_view(by_player.get((name_key(row.player), row.stat)), proj, row.line)

        if proj is None and mkt is None:
            out.append(rec)
            continue

        model_over = None
        if proj is not None:
            m_side, m_prob, p_push = side_probability(
                proj, row.line, s, standard.get((row.player, row.stat))
                if row.odds_type != "standard" else None)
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
            if row.player not in career:
                career[row.player] = player_arrays(logs, row.player, None)
                if "this_season" not in career[row.player].extra:
                    career[row.player].extra["this_season"] = (
                        pl["SEASON_YEAR"] == pl.iloc[0]["SEASON_YEAR"]).to_numpy()
            vals = career[row.player].stat(row.stat)
            rec["hit_l10"] = hit_rate(vals[:10], row.line, side)
            rec["hit_season"] = hit_rate(vals[career[row.player].extra["this_season"]],
                                         row.line, side)
        out.append(rec)
    df = pd.DataFrame(out)
    if "prob" in df.columns:
        df = df.sort_values("prob", ascending=False, na_position="last")
    return df.reset_index(drop=True)
