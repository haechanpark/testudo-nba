"""Testudo: PrizePicks NBA lineup builder.  Run with:  streamlit run app.py"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from testudo import config
from testudo.engine import adjust, lineups as lu_mod, matchup, model
from testudo.feeds import injuries as inj_mod, nba_stats as data, odds as odds_mod
from testudo.feeds import prizepicks as lines_mod
from testudo.store import history, state, tracker
from testudo.ui import charts, math_tab, tables

tables.install()   # every table: all columns left-aligned

ASSETS = Path(__file__).resolve().parent / "assets"

# 240 = starting sidebar width in pixels (it can still be dragged or collapsed)
st.set_page_config(page_title="Testudo", page_icon=str(ASSETS / "favicon.png"),
                   layout="wide", initial_sidebar_state=240)
# logo at the top of the sidebar (hidden with the sidebar when it's collapsed)
st.logo(str(ASSETS / "logo.png"), size="large")

st.markdown(f"<style>{(Path(__file__).resolve().parent / 'testudo' / 'ui' / 'theme.css').read_text()}"
            "</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
# One shared copy of the game logs for the whole app (st.cache_data would hand every caller
# its own fresh copy of the 30,000-row table on every click). Nothing in the app modifies
# it: every function that needs changes works on its own copy. Keyed on the stats'
# last-updated time, so Update NBA stats swaps in the new table.
@st.cache_resource(show_spinner=False, max_entries=1)
def get_logs(logs_version=None) -> pd.DataFrame:
    return data.load_game_logs()


@st.cache_data(show_spinner="Building lineups...", max_entries=20)
def cached_lineups(sel, n_picks, payouts, n_lineups, pool_size, per_player, max_game, min_new,
                   favor_strong=True, allow_below=False, objective="ev"):
    return lu_mod.build_lineups(sel, n_picks, payouts, n_lineups, pool_size,
                                per_player, max_game, min_new,
                                min_ev=None if allow_below else 1.0,
                                favor_strong=favor_strong, objective=objective)


# Positions and current teams are ~700-item tuples. Streamlit hashes cache arguments item
# by item on every call, so they're passed unhashed (leading underscore) together with a
# short digest of their contents (ctx_key), which is what the cache actually keys on.
@st.cache_resource(show_spinner=False, max_entries=2)
def get_adjuster(logs_version, out_keys: tuple, ctx_key: str, _positions: tuple, _teams: tuple):
    return adjust.InjuryAdjuster(get_logs(logs_version), set(out_keys),
                                 positions=dict(_positions),
                                 current_teams=dict(_teams))


@st.cache_resource(show_spinner=False, max_entries=1)
def get_context(logs_version, ctx_key: str, _positions: tuple):
    """Team pace, opponent matchups and point differentials, built once per stats update."""
    return matchup.GameContext(get_logs(logs_version), dict(_positions))


@st.cache_data(show_spinner="Rating lines...", max_entries=3)
def rate_lines(logs_version, use_lines, settings: tuple, quotes, status_items: tuple,
               use_adj: bool, ctx_key: str, _positions: tuple, _teams: tuple,
               use_game: bool = True):
    settings_obj = model.Settings(*settings)
    status = dict(status_items)
    adjuster = None
    if use_adj:
        outs = tuple(sorted(k for k, v in status.items() if v == "out"))
        adjuster = get_adjuster(logs_version, outs, ctx_key, _positions, _teams)
    context = get_context(logs_version, ctx_key, _positions) if use_game else None
    return model.evaluate_lines(use_lines, get_logs(logs_version), settings_obj, quotes,
                                status=status, adjuster=adjuster, context=context)


@st.cache_data(show_spinner=False, max_entries=64)
def team_slack(logs_version, outs: tuple, ctx_key: str, settings: tuple, team: str,
               _positions: tuple, _teams: tuple):
    adjuster = get_adjuster(logs_version, outs, ctx_key, _positions, _teams)
    return adjust.team_beneficiaries(adjuster, get_logs(logs_version), model.Settings(*settings), team)


@st.cache_data(show_spinner=False, max_entries=4)
def cached_positions(logs_version) -> dict:
    return data.load_positions()


@st.cache_data(show_spinner=False, max_entries=16)
def _graded_legs(logs_version, legs, days_done: tuple):
    return tracker.grade_legs(legs, get_logs(logs_version))


def graded_legs(legs):
    """Grading only changes when the stats, the saved picks, or which days are finished
    change (a missing player turns from pending into DNP once his day is over)."""
    days = sorted(legs["game_date"].dropna().unique()) if "game_date" in legs else []
    done = tuple(tracker.day_complete(d, logs) for d in days)
    return _graded_legs(logs_version, legs, done)


@st.cache_data(show_spinner=False, max_entries=16)
def entry_types(probs: tuple, power: dict, flex: dict):
    return lu_mod.compare_entry_types(list(probs), power, flex)


@st.cache_data(show_spinner=False, max_entries=4)
def injury_table(logs_version, report):
    return inj_mod.with_season_stats(report, get_logs(logs_version))


@st.cache_data(show_spinner="Working out tonight's matchups...", max_entries=4)
def matchup_board(logs_version, ctx_key: str, settings: tuple, players: tuple, _positions: tuple):
    """Per game on the board: pace, mismatch, standout defensive matchups, and how much
    tonight's game context moves each rotation player's points / rebounds / assists.
    players: ((player, team, opponent), ...) from tonight's board."""
    ctx = get_context(logs_version, ctx_key, _positions)
    if not ctx.ok:
        return {}
    logs_ = get_logs(logs_version)
    s_ = model.Settings(*settings)
    pos = dict(_positions)
    games: dict = {}
    for player, team, opp in players:
        if team not in ctx.pace or opp not in ctx.pace:
            continue
        g = games.setdefault(frozenset((team, opp)), {"teams": tuple(sorted((team, opp))),
                                                      "rows": []})
        arrays = model.player_arrays(logs_, player, s_.max_games)
        if arrays.n == 0:
            continue
        rec = {"player": player, "team": team, "pos": pos.get(data.name_key(player)) or "",
               "min_delta": 0.0}
        why_all = []
        for stat in ("Points", "Rebounds", "Assists"):
            got = model.project(arrays.df, stat, s_, with_weights=True, arrays=arrays)
            if got is None or got[0].minutes < 15:      # rotation players only
                rec = None
                break
            proj, used, w_stat, _ = got
            f, why = ctx.factor(data.name_key(player), team, opp, used, w_stat, stat,
                                proj.minutes, arrays=arrays)
            rec[stat] = proj.mean * (f - 1)
            if why:
                why_all.append(f"{stat[:3].upper()}: {why}")
        if rec is not None:
            rec["why"] = " · ".join(why_all)
            g["rows"].append(rec)
    names = {"G": "guards", "F": "forwards", "C": "centers"}
    out = {}
    for key, g in games.items():
        a, b = g["teams"]
        exp_pace = ctx.pace[a] + ctx.pace[b] - ctx.league_pace
        gap = ctx.net[a] - ctx.net[b]
        notes = {}
        for team, opp in ((a, b), (b, a)):
            found = []
            for grp, label in names.items():
                allowed = ctx.allowed.get((opp, grp)) or {}
                for col, word in (("PTS", "points"), ("REB", "rebounds"), ("AST", "assists")):
                    if col in allowed:
                        found.append((allowed[col] - 1, f"{word} to {label}"))
            found.sort(key=lambda x: -abs(x[0]))
            notes[team] = [(d, w) for d, w in found[:3] if abs(d) >= 0.04]
        rows = sorted(g["rows"], key=lambda r: -sum(abs(r[k]) for k in
                                                     ("Points", "Rebounds", "Assists")))
        out[key] = {"teams": (a, b), "pace": exp_pace, "league_pace": ctx.league_pace,
                    "gap": gap, "notes": notes,
                    "rows": [r for r in rows if max(abs(r[k]) for k in
                                                    ("Points", "Rebounds", "Assists")) >= 0.1][:6]}
    return out


@st.cache_data(show_spinner=False, max_entries=128)
def matchup_chart(rows):
    return charts.matchup_spec(rows)


@st.cache_data(show_spinner=False, max_entries=128)
def lineup_color(r) -> str:
    """Row color for a graded lineup, by how close it came: green = every leg hit,
    lime = one miss, yellow = at least half hit, red = under half (deeper with fewer
    hits). Refunds are grey; pending lineups stay uncolored."""
    hits, decided = r.get("hits"), r.get("decided")
    if hits is None or pd.isna(hits):
        return ""
    if str(r.get("result", "")).startswith("refunded") or not decided:
        return "background-color: rgba(150, 160, 180, 0.12)"
    misses, share = decided - hits, hits / decided
    if misses == 0:
        return "background-color: rgba(52, 245, 160, 0.30)"
    if misses == 1:
        return "background-color: rgba(170, 230, 70, 0.26)"
    if share >= 0.5:
        return "background-color: rgba(255, 196, 61, 0.24)"
    return f"background-color: rgba(255, 82, 120, {0.40 - 0.3 * share:.2f})"


def money(x):
    return f"-${abs(x):,.2f}" if x < 0 else f"+${x:,.2f}"


def pct(x):
    return None if x is None or pd.isna(x) else f"{x:.1%}"


def chips(items, tip: str = "") -> None:
    """A row of compact status pills: items are (value, label) pairs; a label-only item
    is a plain pill. tip shows on hover."""
    import html as _html
    parts = []
    for it in items:
        if it is None:
            continue
        value, label = it if isinstance(it, tuple) else (it, "")
        v = f"<b>{_html.escape(str(value))}</b>" if value != "" else ""
        parts.append(f'<span class="chip">{v}{" " if v and label else ""}'
                     f'{_html.escape(str(label))}</span>')
    title = f' title="{_html.escape(tip)}"' if tip else ""
    st.markdown(f'<div class="chips"{title}>{"".join(parts)}</div>', unsafe_allow_html=True)


def legend(items, tip: str = "") -> None:
    """A row of colored dots with labels, for tables colored by result."""
    import html as _html
    parts = "".join(f'<span class="dot" style="background:{c}"></span>{_html.escape(l)}'
                    f'<span class="gap"></span>' for c, l in items)
    title = f' title="{_html.escape(tip)}"' if tip else ""
    st.markdown(f'<div class="legend"{title}>{parts}</div>', unsafe_allow_html=True)


def nice_day(day: str) -> str:
    ts = pd.Timestamp(day)
    return f"{ts:%A, %B} {ts.day}"


def side_label(text: str, first: bool = False):
    cls = "side-label first" if first else "side-label"
    st.sidebar.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- sidebar
side_label("Data", first=True)
if st.sidebar.button("Update NBA stats", width="stretch"):
    status = st.sidebar.empty()
    try:
        n = data.update_game_logs(progress=status.caption)
        status.success(f"Saved {n:,} player-games.")
        get_logs.clear()
    except Exception as exc:
        status.error(str(exc))
def clock(ts) -> str:
    """'Nov 14, 9:31 PM' (today: just '9:31 PM')."""
    ts = pd.Timestamp(ts)
    hm = f"{ts:%I:%M %p}".lstrip("0")
    now = pd.Timestamp.now(tz=ts.tzinfo) if ts.tzinfo else pd.Timestamp.now()
    return hm if ts.date() == now.date() else f"{ts:%b} {ts.day}, {hm}"


_stats_at = data.logs_last_updated()
st.sidebar.caption(f"Updated {clock(_stats_at)}" if _stats_at else "No stats yet")

side_label("Injuries")
if st.sidebar.button("Update injury report", width="stretch"):
    try:
        inj_mod.fetch()
        st.session_state.inj_err = None
    except Exception as exc:
        st.session_state.inj_err = str(exc)
# refresh automatically once per session when it's missing or over 45 minutes old
inj_report = inj_mod.load_cached()
if not st.session_state.get("inj_auto_tried"):
    st.session_state.inj_auto_tried = True
    stale = inj_report.empty or (pd.Timestamp.now(tz="UTC")
                                 - pd.Timestamp(inj_report["fetched_at"].iloc[0])) > pd.Timedelta(minutes=45)
    if stale:
        try:
            inj_report = inj_mod.fetch()
        except Exception as exc:
            st.session_state.inj_err = str(exc)
    inj_report = inj_mod.load_cached()
if st.session_state.get("inj_err"):
    st.sidebar.caption("Couldn't reach the injury report. Use the overrides on Lines & legs.")
if inj_report.empty:
    st.sidebar.caption("No injury report loaded yet.")
else:
    kinds = inj_report["status"].map(inj_mod.classify)
    t = pd.Timestamp(inj_report["fetched_at"].iloc[0]).tz_convert("America/Los_Angeles")
    st.sidebar.caption(f"{int((kinds == 'out').sum())} out · {int((kinds == 'questionable').sum())} "
                       f"day-to-day  \nUpdated {clock(t)}")

# shared context for the injury model: listed positions (NBA.com, then the injury
# report) and current teams, computed once per run
logs_version = data.logs_last_updated()
positions = dict(cached_positions(logs_version))
for k, v in zip(inj_report.get("player_key", []), inj_report.get("position", [])):
    if v:
        positions.setdefault(k, v)
POS_T = tuple(sorted(positions.items()))
TEAMS_T = tuple(sorted(inj_mod.current_teams(inj_report).items())) if not inj_report.empty else ()
CTX_KEY = hashlib.md5(repr((POS_T, TEAMS_T)).encode()).hexdigest()

logs = get_logs(logs_version)

# reopen where you left off: the last board you loaded, your Use ticks and controls
if "lines" not in st.session_state:
    saved_board, board_meta = state.load_board()
    if saved_board is not None:
        st.session_state.lines = saved_board
        st.session_state.board_meta = board_meta
if "ui" not in st.session_state:
    st.session_state.ui = state.get("ui", {}) or {}
    st.session_state.ui_saved = dict(st.session_state.ui)
    st.session_state.leg_overrides = state.get("leg_overrides", {}) or {}
UI = st.session_state.ui          # saved values, fixed for this session (used as defaults)


def remember(name: str, value):
    """Save a control's value for next time (only when it changed)."""
    saved = st.session_state.ui_saved
    if saved.get(name) != value:
        saved[name] = value
        state.put("ui", saved)
    return value


def set_lines(df: pd.DataFrame, source: str):
    st.session_state.lines = df
    state.save_board(df, source)
    st.session_state.board_meta = state.get("board_meta", {})


st.markdown('<div class="brand">Testudo</div>', unsafe_allow_html=True)
if logs.empty:
    st.warning("No NBA stats yet. Click **Update NBA stats** in the sidebar (about a minute).")

tab_legs, tab_lineups, tab_player, tab_inj, tab_match, tab_track, tab_hist, tab_math, tab_set = \
    st.tabs(["Lines & legs", "Lineups", "Player lookup", "Injuries", "Matchups", "Tracker",
             "History", "Quantitative Model", "Settings"])

# ---------------------------------------------------------------- settings (first: every
# other tab uses them, and a tab can be filled before the ones to its left)
with tab_set:
    set_l, set_r = st.columns([3, 2], gap="large")
    with set_l:
        st.markdown("#### Model", help="Changes apply right away to every tab and are "
                                        "remembered. The Quantitative Model tab explains every "
                                        "setting and how the defaults were chosen.")
        sa, sb = st.columns(2, gap="medium")
        with sa:
            half_life_ = st.slider("Recency half-life", 3, 40, UI.get("set_Recency half-life", config.HALF_LIFE_GAMES),
                                   help="In games. Lower = recent games count more.")
            minutes_hl_ = st.slider("Minutes half-life", 1, 20, UI.get("set_Minutes half-life", config.MINUTES_HALF_LIFE),
                                    help="In games. How fast projected minutes react to a "
                                         "role change.")
            prev_w_ = st.slider("Last season weight", 0.0, 1.0, UI.get("set_Last season weight", config.PREV_SEASON_WEIGHT), 0.05,
                                help="0.25 = last season's games count a quarter as much.")
            min_games_ = st.slider("Minimum games", 3, 30, UI.get("set_Minimum games", config.MIN_GAMES),
                                   help="Players with fewer games aren't rated.")
        with sb:
            line_w_ = st.slider("Trust in the line", 0.0, 0.9, UI.get("set_Trust in the line", config.LINE_WEIGHT), 0.05,
                                help="Blend the projection toward the PrizePicks line. The line "
                                     "knows about injuries and news; this model doesn't.")
            book_w_ = st.slider("Trust in books", 0.0, 1.0, UI.get("set_Trust in books", config.BOOK_WEIGHT), 0.05,
                                help="When sportsbook odds are loaded: 0.7 = 70% books, "
                                     "30% model.")
            shrink_ = st.slider("Shrink toward 50%", 0.0, 0.8, UI.get("set_Shrink toward 50%", config.SHRINK), 0.05,
                                help="Simple models are overconfident. Lower it only once "
                                     "History shows well-calibrated probabilities.")
            max_games_ = st.slider("Games used", 10, 120, int(UI.get("set_Games used", 60)), 5,
                                   help="How many of each player's most recent games the model "
                                        "looks at (both seasons count; last season at its own "
                                        "weight). Fewer = only current form; more = steadier, "
                                        "and a better read on how much he swings. With a 12-game "
                                        "half-life, games past ~40 back carry little weight.")
            if min_games_ > max_games_:
                st.caption(f"Minimum games capped at {max_games_} (can't exceed Games used).")
                min_games_ = max_games_
        for k_, v_ in (("Recency half-life", half_life_), ("Minutes half-life", minutes_hl_),
                       ("Last season weight", prev_w_), ("Minimum games", min_games_),
                       ("Trust in the line", line_w_), ("Trust in books", book_w_),
                       ("Shrink toward 50%", shrink_), ("Games used", max_games_)):
            remember(f"set_{k_}", v_)
        s = model.Settings(half_life=half_life_, minutes_half_life=minutes_hl_,
                           prev_season_weight=prev_w_, line_weight=line_w_, book_weight=book_w_,
                           shrink=shrink_, min_games=min_games_, max_games=max_games_)
        st.markdown("#### Adjustments")
        ta, tb = st.columns(2, gap="medium")
        use_inj_adj = ta.toggle("Injury Burden", value=bool(UI.get("set_inj", True)),
                                help="Adjust for injured teammates: when a teammate is out, shift "
                                     "minutes and shots to the players likely to absorb them "
                                     "(same role first). Sized from a backtest: it grows with "
                                     "how many shots the team is missing. Nothing for a "
                                     "low-usage role player, up to 45% of the raw estimate when "
                                     "40+ shots a game are out; rebounds and assists move less "
                                     "than scoring.")
        use_game_adj = tb.toggle("Pace & matchup", value=bool(UI.get("set_game", True)),
                                 help="Scale projections for tonight's expected pace, what the "
                                      "opponent allows to the player's position, and blowout "
                                      "risk for starters. Small by design: usually within 3%.")
        remember("set_inj", use_inj_adj)
        remember("set_game", use_game_adj)
        if st.button("Reset to defaults", help="Put every setting and payout back to the "
                                                "defaults."):
            for k_ in [k_ for k_ in st.session_state.ui_saved if k_.startswith("set_")]:
                st.session_state.ui_saved.pop(k_, None)
                UI.pop(k_, None)
            state.put("ui", st.session_state.ui_saved)
            st.rerun()
    with set_r:
        st.markdown("#### Payouts", help="Multiplier of your stake for each number of hits. "
                                          "Check against your entry screen; they vary by state.")
        power_txt = st.text_area("Power", UI.get("set_power", json.dumps(config.POWER_PAYOUTS)),
                                 height=90)
        flex_txt = st.text_area("Flex", UI.get("set_flex", json.dumps(config.FLEX_PAYOUTS)),
                                height=130)
        try:
            to_int = lambda d: {int(k): {int(h): float(m) for h, m in v.items()}
                                for k, v in d.items()}
            POWER, FLEX = to_int(json.loads(power_txt)), to_int(json.loads(flex_txt))
            remember("set_power", power_txt)
            remember("set_flex", flex_txt)
        except Exception:
            st.error("Couldn't read payouts; using defaults.")
            POWER, FLEX = config.POWER_PAYOUTS, config.FLEX_PAYOUTS

# ---------------------------------------------------------------- tab: lines & legs
with tab_legs:
    lines_df = st.session_state.get("lines")
    with st.expander("Load tonight's lines", expanded=lines_df is None):
        saved_key = odds_mod.load_key()
        pp_stats = set(lines_df["stat"]) if lines_df is not None else set()
        default_stats = [x for x in odds_mod.DEFAULT_MARKETS if not pp_stats or x in pp_stats]
        # one shared grid so both halves line up row by row
        widths = [1.25, 1, 0.25, 2.1, 1.05]
        g1 = st.columns(widths, vertical_alignment="center")
        g1[0].markdown("**PrizePicks**")
        g1[3].markdown("**Sportsbook odds**")
        with g1[4].popover("API key ✓" if saved_key else "Add API key", width="stretch"):
            st.caption("Free at the-odds-api.com: 500 credits a month.")
            key_in = st.text_input("The Odds API key", value=saved_key, type="password",
                                   label_visibility="collapsed", placeholder="API key")
            if st.button("Save key", width="stretch") and key_in.strip():
                odds_mod.save_key(key_in)
                st.rerun()
        g2 = st.columns(widths, vertical_alignment="center")
        fetch_pp = g2[0].button("Fetch PrizePicks board", type="primary", width="stretch",
                                help="Unofficial feed: it may fail or change without notice.")
        with g2[1].popover("Paste / upload", width="stretch"):
            t_paste, t_up = st.tabs(["Paste", "Upload CSV"])
            with t_paste:
                pasted = st.text_area("Lines", placeholder=lines_mod.SAMPLE_CSV, height=110,
                                      label_visibility="collapsed",
                                      help="One line per row: player,stat,line. Stat names "
                                           "must match PrizePicks: "
                                           + ", ".join(config.STAT_MAP))
                if st.button("Use these lines", width="stretch"):
                    try:
                        set_lines(lines_mod.parse_lines_text(pasted), "pasted lines")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Couldn't read that: {exc}")
            with t_up:
                up = st.file_uploader("CSV with player, stat, line", type="csv",
                                      label_visibility="collapsed")
                if up is not None:
                    sig = hash(up.getvalue())
                    if st.session_state.get("upload_sig") != sig:   # only once per file
                        st.session_state.upload_sig = sig
                        set_lines(lines_mod.parse_lines_text(up.getvalue().decode("utf-8")),
                                  "uploaded CSV")
        odds_stats = g2[3].multiselect("Stats", list(odds_mod.MARKETS), default=default_stats,
                                       label_visibility="collapsed",
                                       placeholder="Stats to fetch",
                                       help="Each stat costs 1 credit per game. The free plan "
                                            "has 500 credits a month: points, rebounds and "
                                            "assists once a night lasts most of the month.")
        fetch_odds = g2[4].button("Fetch odds", width="stretch",
                                  disabled=not saved_key or lines_df is None or not odds_stats,
                                  help="Load PrizePicks lines and add an API key first.")
        n_games = (max(1, lines_df["team"].nunique() // 2)
                   if lines_df is not None and "team" in lines_df else 10)
        cost = n_games * len(odds_stats)
        g3 = st.columns([widths[0] + widths[1], widths[2], widths[3] + widths[4]])
        if fetch_pp:
            try:
                set_lines(lines_mod.fetch_prizepicks_nba(), "PrizePicks")
                st.rerun()
            except Exception as exc:
                g3[0].error(f"{exc}\n\nTry again in a while, or use Paste / upload.")
        with g3[2]:
            st.caption(f"≈{cost} credits a fetch ({n_games} games × {len(odds_stats)} stats) · "
                       f"about {500 // max(1, cost)} fetches a month free")
            status = st.empty()
            if fetch_odds:
                try:
                    dates = {model.game_date_et(t) for t in lines_df["start_time"].unique()}
                    games = odds_mod.list_games(saved_key, dates)
                    res = odds_mod.fetch_odds(saved_key, games, odds_stats,
                                              progress=status.caption)
                    msg = f"Loaded {res['rows']:,} sportsbook lines for {len(games)} games."
                    if res["remaining"] is not None:
                        msg += f" {float(res['remaining']):,.0f} credits left this month."
                    if res["skipped_markets"]:
                        msg += " Not available: " + ", ".join(res["skipped_markets"]) + "."
                    st.session_state.odds_msg = msg
                    st.rerun()
                except Exception as exc:
                    status.error(str(exc))
            if st.session_state.get("odds_msg"):
                st.caption(st.session_state.odds_msg)

    lines_df = st.session_state.get("lines")
    meta = st.session_state.get("board_meta") or {}
    if lines_df is not None and meta.get("saved_at"):
        when = pd.Timestamp(meta["saved_at"])
        chips([(meta.get("source", "lines"), "board"), (f"{len(lines_df):,}", "lines"),
               (f"{when:%a %b} {when.day}, {when:%I:%M %p}".replace(", 0", ", "), "loaded")],
              tip="Kept until its games are over; fetch again for line moves.")
    if lines_df is not None and not lines_df.empty and not logs.empty:
        dates = {model.game_date_et(t) for t in lines_df["start_time"].unique()}
        cached = odds_mod.load_cached_odds()
        if not cached.empty:
            cached = cached[cached["commence_time"].map(model.game_date_et).isin(dates)]
        quotes = odds_mod.fair_quotes(cached) if not cached.empty else None

        f1, f2, f3, f4 = st.columns([2, 1.3, 1.5, 2.5])
        # top of the range at the far right = no upper limit
        lo0 = min(max(float(UI.get("min_prob", 0.57)), 0.50), 0.90)
        hi0 = min(max(float(UI.get("max_prob", 0.90)), lo0), 0.90)
        min_prob, max_prob = f1.slider(
            "Auto-select legs rated between", 0.50, 0.90, (lo0, hi0), 0.005,
            help="A 4-pick Power needs about 56.2% per leg to break even; 6-pick Flex about "
                 "54.2%. Lower the top to skip legs rated suspiciously high (often missed "
                 "news); at the far right there's no upper limit.")
        all_lines = f2.checkbox("All lines", value=not bool(UI.get("only_std", True)),
                                help="Off (default): standard lines only. On: also rate demons "
                                     "and goblins, which pay differently from the payout table.")
        only_std = not all_lines
        need_books = f3.checkbox("Require sportsbook odds", value=False,
                                 disabled=quotes is None,
                                 help="Only auto-select legs the sportsbooks also price.")
        search = f4.text_input("Filter players or stats", placeholder="e.g. Jokic, Rebounds")
        remember("min_prob", min_prob)
        remember("max_prob", max_prob)
        remember("only_std", only_std)

        use_lines = lines_df[lines_df["odds_type"] == "standard"] if only_std else lines_df
        # Lines for games that have started are dropped, as PrizePicks does. Without this, a
        # saved board would keep re-rating them (e.g. after Update NBA stats) and overwrite
        # their pregame picks in History, using box scores from the games themselves.
        started = (pd.to_datetime(use_lines["start_time"], errors="coerce", utc=True)
                   <= pd.Timestamp.now(tz="UTC")) if "start_time" in use_lines else None
        n_started = int(started.sum()) if started is not None else 0
        if n_started:
            use_lines = use_lines[~started.to_numpy()]
            st.caption(f"{n_started:,} lines hidden because their games have started. History "
                       "keeps their pregame ratings.")

        # injury overrides for late news the report doesn't have yet
        board_teams = set(logs.loc[logs["NAME_KEY"].isin(
            use_lines["player"].map(data.name_key)), "TEAM_ABBREVIATION"])
        recent_names = sorted(logs.loc[(logs["SEASON_YEAR"] == logs["SEASON_YEAR"].max())
                                       & logs["TEAM_ABBREVIATION"].isin(board_teams),
                                       "PLAYER_NAME"].unique())
        flagged = sorted(inj_report.loc[inj_report["status"].map(inj_mod.classify)
                                        .isin(["out", "questionable"]), "player"].unique())
        with st.expander("Injury overrides"):
            o1, o2 = st.columns(2)
            force_out = o1.multiselect("Also treat as OUT", recent_names, key="force_out",
                                       help="For late scratches the report doesn't show yet.")
            force_play = o2.multiselect("Treat as playing (ignore the report)", flagged,
                                        key="force_play",
                                        help="For players listed out or day-to-day who are "
                                             "actually playing.")
        status = inj_mod.status_map(inj_report, force_out, force_play)
        legs = rate_lines(logs_version, use_lines, dataclasses.astuple(s), quotes,
                          tuple(sorted(status.items())), use_inj_adj, CTX_KEY, POS_T, TEAMS_T,
                          use_game_adj)
        if "prob" in legs.columns:
            rated, skipped = legs[legs["prob"].notna()], legs[legs["prob"].isna()]
        else:
            rated, skipped = legs.iloc[0:0], legs

        # keep one copy of every rated line per day for the History tab
        if not rated.empty:
            used = {**dataclasses.asdict(s), "injury_burden": use_inj_adj,
                    "pace_matchup": use_game_adj, "model": config.MODEL_VERSION}
            sig = (int(pd.util.hash_pandas_object(
                rated[["player", "stat", "line", "side", "prob"]], index=False).sum()),
                history.settings_id(used))
            if st.session_state.get("snapshot_sig") != sig:
                history.save_snapshot(rated, used)
                st.session_state.snapshot_sig = sig

        if rated.empty and use_lines.empty and n_started:
            st.info("Every game on this board has started. Fetch the board again for the "
                    "next slate.")
            st.session_state.selected_legs = None
        elif rated.empty:
            st.warning("None of these lines matched a player with enough games. "
                       "Check the skipped list below, or update NBA stats.")
            st.session_state.selected_legs = None
        else:
            auto = rated["prob"] >= min_prob
            if max_prob < 0.90:
                auto &= rated["prob"] <= max_prob
            if "injury" in rated:
                auto &= rated["injury"].fillna("") != "GTD"   # day-to-day: pick by hand
            if need_books:
                auto &= rated["books"].fillna(0) > 0
            # your own ticks (saved): applied on top of the auto-selection
            otype = rated["odds_type"].fillna("standard") if "odds_type" in rated else "standard"
            leg_id = (rated["player"] + "|" + rated["stat"] + "|" + rated["line"].map("{:g}".format)
                      + "|" + rated["side"] + "|" + otype)
            overrides = st.session_state.leg_overrides
            base = auto.copy()
            ov = leg_id.map(overrides)
            base[ov.notna()] = ov[ov.notna()].astype(bool)
            view = rated.copy()
            view.insert(0, "use", base)
            for c in ("prob", "p_book", "p_model", "hit_l10", "hit_season"):
                if c in view.columns:
                    view[c] = pd.to_numeric(view[c], errors="coerce") * 100
            for c in ("book_line", "projection", "sd", "proj_min", "games"):
                if c in view.columns:
                    view[c] = pd.to_numeric(view[c], errors="coerce")
            # sportsbook columns as text so missing values show blank, not "None"
            view["p_book"] = view["p_book"].map(lambda x: "" if pd.isna(x) else f"{x:.1f}%")
            view["book_line"] = view["book_line"].map(lambda x: "" if pd.isna(x) else f"{x:g}")
            view["books"] = pd.to_numeric(view["books"], errors="coerce").map(
                lambda b: "" if pd.isna(b) or b == 0 else str(int(b)))
            for c in ("team", "opponent", "injury", "inj_note"):
                if c in view.columns:
                    view[c] = view[c].fillna("")
            if search:
                terms = [t.strip().lower() for t in search.split(",") if t.strip()]
                hay = (view["player"] + " " + view["stat"] + " " + view["team"].fillna("")).str.lower()
                view = view[hay.apply(lambda h: any(t in h for t in terms))]
            with_books = int((rated["books"].fillna(0) > 0).sum())
            odds_age = ""
            if quotes is not None:
                try:
                    t = pd.Timestamp(quotes["fetched_at"].iloc[0]).tz_convert("America/Los_Angeles")
                    odds_age = f" (fetched {t:%I}".replace(" 0", " ") + f":{t:%M %p})"
                except Exception:
                    pass
            n_out = int((skipped.get("injury", pd.Series(dtype=str)) == "OUT").sum())
            n_gtd = int((rated.get("injury", pd.Series(dtype=str)) == "GTD").sum())
            n_adj = int(rated.get("inj_adj", pd.Series(dtype=float)).notna().sum())
            chips([(f"{int(auto.sum())} / {len(rated)}", "selected"),
                   (with_books, "with odds" + odds_age),
                   (n_out, "OUT, skipped") if status else None,
                   (n_gtd, "day-to-day") if status else None,
                   (n_adj, "IB-adjusted") if status else None],
                  tip="Day-to-day players aren't auto-selected. Re-fetch odds close to game "
                      "time; lines move.")

            if "inj_adj" in view:
                view["inj_adj"] = pd.to_numeric(view["inj_adj"], errors="coerce").map(
                    lambda x: "" if pd.isna(x) else f"{x:+.1f}")
            if "game_adj" in view:
                view["game_adj"] = pd.to_numeric(view["game_adj"], errors="coerce").map(
                    lambda x: "" if pd.isna(x) else f"{x:+.1f}")
                view["game_note"] = view["game_note"].fillna("")
            view["odds_type"] = (view["odds_type"].fillna("standard")
                                 if "odds_type" in view else "standard")
            # grouped: the pick | model vs books | projection | injury burden | track record |
            # game context | games played
            cols = ["use", "player", "injury", "stat", "line", "side", "prob", "odds_type",
                    "p_model", "p_book", "book_line",
                    "projection", "sd", "proj_min",
                    "inj_adj", "inj_note",
                    "hit_l10", "hit_season",
                    "team", "opponent", "game_adj", "game_note",
                    "games"]
            if quotes is None:   # no sportsbook odds loaded: those columns would be empty
                cols = [c for c in cols if c not in ("p_book", "book_line", "p_model")]
            if not status:
                cols = [c for c in cols if c not in ("injury", "inj_adj", "inj_note")]
            cols = [c for c in cols if c in view.columns]
            edited = st.data_editor(
                view[cols],
                hide_index=True,
                width="stretch",
                height=760,
                disabled=[c for c in cols if c != "use"],
                column_config={
                    "use": st.column_config.CheckboxColumn(
                        " ", width=36, help="Use this leg in lineups"),
                    "player": st.column_config.TextColumn("Player", width="medium"),
                    "team": st.column_config.TextColumn("Team", width="small"),
                    "opponent": st.column_config.TextColumn("Opp", width="small"),
                    "stat": st.column_config.TextColumn("Stat", width="medium"),
                    "line": st.column_config.NumberColumn("Line", format="%.1f", width="small"),
                    "odds_type": st.column_config.TextColumn(
                        "Type", width="small",
                        help="standard, goblin (easier line, lower payout) or demon (harder "
                             "line, higher payout)"),
                    "side": st.column_config.TextColumn("Side", width="small"),
                    "prob": st.column_config.ProgressColumn("Prob", min_value=50, max_value=75,
                                                            format="%.1f%%"),
                    "p_book": st.column_config.TextColumn(
                        "Books", width="small",
                        help="Sportsbooks' fair probability at this PrizePicks line"),
                    "book_line": st.column_config.TextColumn(
                        "Book line", width="small",
                        help="Typical sportsbook line (median across books)"),
                    "books": st.column_config.TextColumn("#", width="small",
                                                           help="Number of sportsbooks"),
                    "injury": st.column_config.TextColumn(
                        "Inj", width=48, help="GTD = listed day-to-day on the injury report"),
                    "inj_adj": st.column_config.TextColumn(
                        "IB", width="small",
                        help="Injury Burden: how much injured teammates added to (or took "
                             "from) this projection. Same numbers as the IB chart on the "
                             "Injuries tab."),
                    "inj_note": st.column_config.TextColumn(
                        "Teammates out", width="medium",
                        help="Injured teammates and how much each one shifts this projection"),
                    "game_adj": st.column_config.TextColumn(
                        "GA", width="small",
                        help="Game adjustment: how much tonight's pace, the opponent and "
                             "blowout risk moved the projection"),
                    "game_note": st.column_config.TextColumn(
                        "Pace", width="medium",
                        help="pace = expected speed of this game vs the player's usual games; "
                             "matchup = what this opponent allows to his position; blowout = "
                             "starters sit early in lopsided games"),
                    "p_model": st.column_config.NumberColumn("Model", format="%.1f%%",
                                                             width="small"),
                    "projection": st.column_config.NumberColumn(
                        "Proj", format="%.1f", width="small",
                        help="Model projection before blending toward the line"),
                    "sd": st.column_config.NumberColumn("Swing", format="%.1f", width="small"),
                    "proj_min": st.column_config.NumberColumn("Min", format="%.1f", width="small"),
                    "hit_l10": st.column_config.NumberColumn("L10", format="%.0f%%", width="small"),
                    "hit_season": st.column_config.NumberColumn("Season", format="%.0f%%",
                                                                width="small"),
                    "games": st.column_config.NumberColumn("GP", width="small"),
                },
                key=f"legs_editor_{len(view)}_{min_prob}_{max_prob}_{search}",
            )
            # ticks apply to visible rows; hidden (filtered) rows keep the auto-selection
            chosen = base.copy()
            chosen.loc[edited.index] = edited["use"].to_numpy() if len(edited) else []
            st.session_state.selected_legs = rated.loc[chosen].copy()
            # remember ticks that differ from the auto-selection, for this board's legs
            new_ov = {k: bool(v) for k, v, a in zip(leg_id, chosen, auto) if bool(v) != bool(a)}
            on_board = set(leg_id)
            if new_ov != {k: v for k, v in overrides.items() if k in on_board}:
                kept = {k: v for k, v in overrides.items() if k not in on_board}
                kept.update(new_ov)
                kept = dict(list(kept.items())[-1000:])   # old boards' ticks age out
                st.session_state.leg_overrides = kept
                state.put("leg_overrides", kept)

        if not skipped.empty:
            with st.expander(f"{len(skipped)} lines skipped"):
                st.dataframe(skipped[["player", "stat", "line", "note"]], hide_index=True,
                             width="stretch")
    elif lines_df is not None and lines_df.empty:
        st.info("No lines found.")

# ---------------------------------------------------------------- tab: lineups
with tab_lineups:
    sel = st.session_state.get("selected_legs")
    n_alt = 0
    if sel is not None and "odds_type" in sel:
        # goblin / demon payouts aren't published and vary pick by pick, so lineup returns
        # for them can't be worked out: lineups use standard legs only
        alt_leg = sel["odds_type"].fillna("standard") != "standard"
        n_alt = int(alt_leg.sum())
        sel = sel[~alt_leg]
    if n_alt:
        st.caption(f"{n_alt} goblin/demon leg{'s' if n_alt != 1 else ''} left out: their "
                   "payouts aren't published and change pick by pick, so lineup returns "
                   "can't be calculated for them.")
    if sel is None or sel.empty:
        st.info("Load lines and tick some legs in **Lines & legs** first.")
    else:
        st.subheader("Which entry type?",
                     help="Uses your best legs for each size. Higher return usually means "
                          "bigger swings; Flex pays something far more often. Lineups assume "
                          "legs are independent, so keep same-game legs limited.")
        comp = entry_types(tuple(sel["prob"].tolist()), POWER, FLEX)
        comp_view = comp.assign(**{
            "expected return": comp["expected return"].map(lambda x: f"{x:+.1%}"),
            "chance paid": comp["chance paid"].map(pct),
            "break-even per leg": comp["break-even per leg"].map(pct),
        })
        st.dataframe(comp_view, hide_index=True)

        c1, c2, c3, c4 = st.columns(4)
        kind = c1.radio("Type", ["Power", "Flex"], horizontal=True,
                        index=1 if UI.get("kind") == "Flex" else 0)
        sizes = sorted((POWER if kind == "Power" else FLEX).keys())
        want_n = UI.get("n_picks", 6)
        n_picks = c2.select_slider("Picks per lineup", sizes,
                                   value=want_n if want_n in sizes else
                                   (6 if 6 in sizes else sizes[-1]))
        n_lineups = int(c3.number_input("Lineups", 1, 30, int(UI.get("n_lineups", 10))))
        stake = c4.number_input("Stake per lineup ($)", 1.0, 1000.0,
                                float(UI.get("stake", 10.0)), 1.0)
        with st.expander("Diversification", expanded=True):
            d1, d2, d3, d4 = st.columns(4)
            per_player = int(d1.number_input(
                "Max lineups per player", 1, n_lineups, min(int(UI.get("per_player", 3)), n_lineups),
                help=f"No player appears in more than this many of your {n_lineups} lineups."))
            n_players = sel["player"].nunique()
            pool_hi = max(n_picks, min(40, n_players))
            if pool_hi > n_picks:
                pool_size = d2.slider("Leg pool", n_picks, pool_hi,
                                      pool_hi if UI.get("pool_size") in (None, "max")
                                      else min(max(int(UI["pool_size"]), n_picks), pool_hi),
                                      help="How many of your best selected legs (one per "
                                           "player) the builder can use.")
            else:   # too few players selected for a choice: use them all
                pool_size = pool_hi
                d2.caption(f"Leg pool: all {n_players} selected players")
            max_game = d3.slider("Max legs per game", 1, n_picks,
                                 min(int(UI.get("max_game", 2)), n_picks))
            min_new = d4.slider("Min different legs between lineups", 1, n_picks,
                                min(int(UI.get("min_new", 2)), n_picks))
            e1, e2, e3 = st.columns([1, 1, 1.2])
            favor_strong = e1.toggle(
                "Favor stronger legs", value=bool(UI.get("favor_strong", True)),
                help="On: your highest-rated legs can appear in up to Max lineups per player, "
                     "the lowest-rated in just one, the rest in between. Off: every player "
                     "gets the same limit.")
            allow_below = e2.toggle(
                "Show lineups below break-even", value=bool(UI.get("allow_below", False)),
                help="Off: only lineups whose expected return is positive. On: also the best "
                     "lineups that fall short, marked with their (negative) expected return.")
            goal = e3.radio(
                "Build for", ["Best return", "Most likely to pay"], horizontal=True,
                index=1 if UI.get("goal") == "Most likely to pay" else 0,
                help="Best return: highest expected profit first. Most likely to pay: highest "
                     "chance of winning something first, usually with a smaller top prize.")
            for k, v in (("kind", kind), ("n_picks", n_picks), ("n_lineups", n_lineups),
                         ("stake", stake), ("per_player", per_player), ("max_game", max_game),
                         ("min_new", min_new), ("favor_strong", favor_strong),
                         ("allow_below", allow_below), ("goal", goal),
                         ("pool_size", "max" if pool_size == pool_hi else pool_size)):
                remember(k, v)
            need = -(-(n_lineups * n_picks) // per_player)
            if n_players < need:
                st.caption(f"{n_lineups} lineups × {n_picks} picks with at most {per_player} "
                           f"per player needs at least {need} players; you have {n_players}.")

        payouts = (POWER if kind == "Power" else FLEX)[n_picks]
        built, report = cached_lineups(sel, n_picks, payouts, n_lineups, pool_size,
                                       per_player, max_game, min_new, favor_strong, allow_below,
                                       "paid" if goal == "Most likely to pay" else "ev")
        be = lu_mod.breakeven_prob(payouts, n_picks)
        top = sel["prob"].sort_values(ascending=False).head(n_picks)
        chips([(f"{be:.1%}", "break-even per leg"),
               (f"{top.mean():.1%}", f"your best {len(top)} average"),
               ("", "above break-even" if top.mean() >= be
                else "below break-even: expect a loss on average")],
              tip=f"A {n_picks}-pick {kind} breaks even when each leg hits about {be:.1%} of "
                  "the time.")

        if len(built) < n_lineups:
            msg = (f"Built {len(built)} of {n_lineups} lineups. "
                   + lu_mod.shortfall_reason(report, len(built), n_lineups, n_picks))
            (st.info if built else st.warning)(msg)

        if built:
            total_ev = sum(l.ev for l in built) * stake - stake * len(built)
            m1, m2, m3 = st.columns(3)
            m1.metric("Lineups", len(built))
            m2.metric("Total stake", f"${stake * len(built):,.0f}")
            m3.metric("Expected profit", money(total_ev),
                      help="Long-run average if the probabilities are right. Any one night "
                           "will swing far above or below this.")
            pay_txt = lu_mod.payout_label(payouts)
            top_win = stake * lu_mod.max_payout(payouts)
            chips([(pay_txt, "pays"), (f"${top_win:,.0f}", f"top prize on ${stake:,.0f}")])
            grid = st.columns(2)
            for i, l in enumerate(built):
                with grid[i % 2].container(border=True):
                    st.markdown(f"**Lineup {i + 1}** · return {l.ev - 1:+.0%} · paid {l.p_paid:.1%} · "
                                f"all hit {l.p_all:.1%}"
                                + (" · :red[below break-even]" if l.ev < 1 else ""))
                    st.dataframe(
                        l.legs.assign(odds_type=(l.legs["odds_type"].fillna("standard")
                                                 if "odds_type" in l.legs else "standard"))
                        [["player", "team", "stat", "line", "odds_type", "side", "prob"]]
                        .assign(prob=lambda d: d["prob"].map(pct)),
                        hide_index=True, width="stretch",
                        column_config={"odds_type": st.column_config.TextColumn("Type"),
                                       "team": st.column_config.TextColumn("Team")})

            usage = pd.concat([l.legs for l in built]).groupby(["player", "stat", "side", "line"]) \
                .agg(prob=("prob", "first"), lineups=("prob", "size")).reset_index()
            usage["limit"] = usage["player"].map(report.get("caps", {}))
            usage = usage.sort_values(["prob", "lineups"], ascending=False)
            usage["prob"] = usage["prob"].map(pct)
            with st.expander(f"Player usage ({usage['player'].nunique()} players, "
                             f"max {int(usage['lineups'].max())} lineups each)"):
                st.dataframe(usage, hide_index=True)

            if st.button("Save these lineups to the Tracker", type="primary"):
                saved, skipped_n = tracker.save_lineups(built, f"{n_picks}-pick {kind}",
                                                        payouts, stake)
                if saved == 0:
                    st.info(f"All {skipped_n} lineups are already in the Tracker.")
                else:
                    msg = f"Saved {saved} lineup{'s' if saved != 1 else ''}."
                    if skipped_n:
                        msg += f" Skipped {skipped_n} already in the Tracker."
                    st.success(msg + " Update NBA stats after the games to grade them.")


# ---------------------------------------------------------------- tab: player lookup
with tab_player:
    if logs.empty:
        st.info("Load NBA stats first.")
    else:
        names = sorted(logs["PLAYER_NAME"].unique())
        c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
        player = c1.selectbox("Player", names)
        stat = c2.selectbox("Stat", list(config.STAT_MAP))
        pl = model.player_logs(logs, player)
        vals = model.stat_values(pl, stat) if not pl.empty else pd.Series(dtype=float)
        default_line = float(round(vals.head(10).mean()) + 0.5) if len(vals) else 10.5
        line = c3.number_input("Line", 0.0, 120.0, default_line, 0.5)
        mins = c4.number_input("Minutes (0 = auto)", 0.0, 48.0, 0.0, 1.0)

        got = model.project(pl, stat, s, minutes_override=mins or None, with_weights=True)
        proj = got[0] if got else None
        lk_status = inj_mod.status_map(inj_report, st.session_state.get("force_out", []),
                                       st.session_state.get("force_play", []))
        own = lk_status.get(data.name_key(player))
        if own == "out":
            st.error(f"{player} is listed OUT on the injury report.")
        elif own == "questionable":
            st.warning(f"{player} is listed day-to-day on the injury report.")
        lk_note = ""
        if proj is not None and use_inj_adj and not mins:
            outs = tuple(sorted(k for k, v in lk_status.items() if v == "out"))
            lk_adj = get_adjuster(logs_version, outs, CTX_KEY, POS_T, TEAMS_T)
            a = lk_adj.adjust(player, got[1], stat, got[2], got[3], base_mean=proj.mean)
            if a.reasons:
                proj = model.apply_adjustment(proj, a.mean_delta, a.min_delta)
                lk_note = f"Adjusted {a.mean_delta:+.1f} for teammates out: {a.text}."
        # pace / matchup, when tonight's board says who this player's team is facing
        board = st.session_state.get("lines")
        if proj is not None and use_game_adj and not mins and board is not None \
                and "opponent" in board:
            mine = board[board["player"] == player]
            if not mine.empty and isinstance(mine.iloc[0]["opponent"], str):
                opp_ = mine.iloc[0]["opponent"]
                team_ = mine.iloc[0]["team"] or pl.iloc[0]["TEAM_ABBREVIATION"]
                f_, why_ = get_context(logs_version, CTX_KEY, POS_T).factor(
                    data.name_key(player), team_, opp_, got[1], got[2], stat, proj.minutes)
                if why_:
                    lk_note += f" Adjusted {proj.mean * (f_ - 1):+.1f} vs {opp_}: {why_}."
                proj = model.apply_factor(proj, f_)
        if proj is None:
            st.warning(f"{player} has fewer than {s.min_games} games.")
        else:
            side, prob, p_push = model.side_probability(proj, line, s)
            over = prob if side == "more" else 1 - prob
            m = st.columns(5)
            m[0].metric("Projection", f"{proj.mean:.1f}")
            m[1].metric("Typical swing", f"±{proj.sd:.1f}")
            m[2].metric("Projected minutes", f"{proj.minutes:.1f}")
            m[3].metric("P(more)", pct(over))
            m[4].metric("P(less)", pct(1 - over))
            st.caption(f"Probabilities blend the projection {s.line_weight:.0%} toward the "
                       "average that makes this line a 50/50"
                       + (f"; {p_push:.1%} chance of an exact tie." if p_push > 0.001 else ".")
                       + (f" {lk_note}" if lk_note else ""))

            recent = pl.head(20).assign(value=vals.head(20).to_numpy())
            recent["over"] = recent["value"] > line
            recent["game"] = recent["GAME_DATE"].str[5:] + " " + recent["MATCHUP"].str[-3:]
            bars = alt.Chart(recent.iloc[::-1]).mark_bar(cornerRadiusTopLeft=3,
                                                         cornerRadiusTopRight=3).encode(
                x=alt.X("game:N", sort=None, title=None),
                y=alt.Y("value:Q", title=stat),
                color=alt.condition("datum.over", alt.value("#34F5A0"), alt.value("#FF5278")),
                tooltip=["GAME_DATE", "MATCHUP", "MIN", "value"],
            )
            rule = alt.Chart(pd.DataFrame({"y": [line]})).mark_rule(
                strokeDash=[6, 4], color="#F5F7FA").encode(y="y:Q")
            st.altair_chart(bars + rule, width="stretch")
            st.caption(f"Last 20 games. Over {line:g} in {int(recent['over'].head(10).sum())} "
                       f"of last 10 and {int(recent['over'].sum())} of last 20.")

# ---------------------------------------------------------------- tab: injuries
STATUS_STYLE = {
    "out": "background-color: rgba(255, 82, 120, 0.22)",
    "questionable": "background-color: rgba(255, 196, 61, 0.20)",
}

with tab_inj:
    if inj_report.empty:
        st.info("No injury report loaded. Click **Update injury report** in the sidebar.")
    elif logs.empty:
        st.info("Load NBA stats first.")
    else:
        table = injury_table(logs_version, inj_report)
        lines_now = st.session_state.get("lines")
        board_teams_inj = set()
        if lines_now is not None and not lines_now.empty:
            board_teams_inj = set(logs.loc[logs["NAME_KEY"].isin(
                lines_now["player"].map(data.name_key)), "TEAM_ABBREVIATION"])
        i1, i2, i3 = st.columns([1.6, 1.4, 2])
        show = i1.radio("Show", ["Out & day-to-day", "Out", "Day-to-day"], horizontal=True,
                        key="inj_show")
        # label above the switch, like the Show / Find labels beside it
        i2.markdown('<div class="field-label" title="Load tonight\'s lines on Lines & legs to '
                    'use this.">Only teams on tonight\'s board</div>', unsafe_allow_html=True)
        only_board = i2.toggle("Only teams on tonight's board", value=bool(board_teams_inj),
                               disabled=not board_teams_inj, key="inj_board",
                               label_visibility="collapsed")
        isearch = i3.text_input("Find a team or player", key="inj_search",
                                placeholder="e.g. MEM, Grizzlies, Edey")

        view = table[table["kind"].isin(["out", "questionable"])]
        if show == "Out":
            view = view[view["kind"] == "out"]
        elif show == "Day-to-day":
            view = view[view["kind"] == "questionable"]
        if only_board and board_teams_inj:
            view = view[view["team_nba"].isin(board_teams_inj)]
        if isearch:
            q = isearch.strip().lower()
            hay = (view["player"] + " " + view["team_nba"].fillna("") + " "
                   + view["team_nba"].map(inj_mod.TEAM_NAMES).fillna("")).str.lower()
            view = view[hay.str.contains(q, regex=False)]

        t = pd.Timestamp(inj_report["fetched_at"].iloc[0]).tz_convert("America/Los_Angeles")
        n_teams = view["team_nba"].nunique()
        chips([(len(view), "players"), (n_teams, "teams"),
               (f"{t:%I}".lstrip("0") + f":{t:%M %p}", "updated")],
              tip="Season averages are this season's games played. Injury Burden (IB) shows "
                  "which teammates the model expects to absorb the missing production tonight.")

        inj_status = inj_mod.status_map(inj_report, st.session_state.get("force_out", []),
                                        st.session_state.get("force_play", []))
        inj_outs = tuple(sorted(k for k, v in inj_status.items() if v == "out"))

        def fmt_date(x):
            try:
                ts = pd.Timestamp(x)
                return f"{ts:%b} {ts.day}"
            except Exception:
                return ""

        teams = sorted(view["team_nba"].dropna().unique(),
                       key=lambda tm: inj_mod.TEAM_NAMES.get(tm, tm))
        grid = st.columns(2)
        for i, team in enumerate(teams):
            tv = view[view["team_nba"] == team].sort_values(["kind", "MIN"], ascending=[True, False])
            n_out = int((tv["kind"] == "out").sum())
            n_q = int((tv["kind"] == "questionable").sum())
            with grid[i % 2].container(border=True):
                st.markdown(f"#### {inj_mod.TEAM_NAMES.get(team, team)}")
                st.caption(f"{team} · {n_out} out · {n_q} day-to-day")
                num = lambda x, f="{:.1f}": "" if pd.isna(x) else f.format(x)
                shown = pd.DataFrame({
                    "Player": tv["player"].to_numpy(),
                    "Pos": tv["position"].fillna("").to_numpy(),
                    "Status": tv["status"].replace({"Day-To-Day": "GTD", "Suspension": "Susp."}).to_numpy(),
                    "Return": tv["return_date"].map(fmt_date).to_numpy(),
                    "Last game": tv["last_game"].map(fmt_date).to_numpy(),
                    "GP": tv["gp"].map(lambda x: num(x, "{:.0f}")).to_numpy(),
                    "MIN": tv["MIN"].map(num).to_numpy(),
                    "PTS": tv["PTS"].map(num).to_numpy(),
                    "REB": tv["REB"].map(num).to_numpy(),
                    "AST": tv["AST"].map(num).to_numpy(),
                })
                kinds = tv["kind"].to_numpy()
                # one style per row, set for the whole table in a single pass
                row_css = [STATUS_STYLE.get(k, "") for k in kinds]
                styled = shown.style.apply(
                    lambda df: pd.DataFrame([[c] * df.shape[1] for c in row_css],
                                            index=df.index, columns=df.columns), axis=None)
                narrow = st.column_config.TextColumn(width=42)
                st.dataframe(styled, hide_index=True, width="stretch", column_config={
                    "Player": st.column_config.TextColumn(width=132),
                    "Pos": st.column_config.TextColumn(width=40),
                    "Status": st.column_config.TextColumn(
                        width=52, help="GTD = day-to-day (game-time decision)"),
                    "Return": st.column_config.TextColumn(width=58, help="ESPN's estimated return"),
                    "GP": narrow, "MIN": narrow, "PTS": narrow, "REB": narrow, "AST": narrow,
                    "Last game": st.column_config.TextColumn(
                        "Last GP", width=58, help="The last game he played this season"),
                })
                # injury burden (IB): who absorbs the missing production tonight
                if use_inj_adj and n_out:
                    slack = team_slack(logs_version, inj_outs, CTX_KEY, dataclasses.astuple(s),
                                       team, POS_T, TEAMS_T)
                    st.markdown('<div class="ib-label">Injury Burden (IB)</div>',
                                unsafe_allow_html=True)
                    if slack:
                        st.vega_lite_chart(spec=charts.ib_spec(slack), width="stretch")
                    else:
                        st.caption("No change: teammates' recent stats already reflect it.",
                                   help="These players have been out long enough that their "
                                        "teammates' recent games already include the extra "
                                        "minutes and shots.")
                # notes last
                notes = [f"**{r.player}:** {r.comment}" for r in tv.itertuples()
                         if isinstance(r.comment, str) and r.comment.strip()]
                if notes:
                    with st.expander("Notes"):
                        st.markdown("\n\n".join(notes))

# ---------------------------------------------------------------- tab: matchups
with tab_match:
    board_df = st.session_state.get("lines")
    if board_df is None or board_df.empty or "opponent" not in board_df:
        st.info("Load tonight's board on **Lines & legs** to see its matchups.")
    elif logs.empty:
        st.info("Click **Update NBA stats** in the sidebar first.")
    else:
        bd = board_df[board_df["opponent"].notna() & board_df["team"].notna()].copy()
        bd["t0"] = pd.to_datetime(bd["start_time"], errors="coerce", utc=True)
        now_ = pd.Timestamp.now(tz="UTC")
        started_ = (bd["t0"] <= now_).to_numpy()
        upcoming = bd[~started_]
        n_started = len({frozenset(x) for x in zip(bd["team"][started_], bd["opponent"][started_])})
        players_t = tuple(sorted(set(zip(upcoming["player"], upcoming["team"],
                                         upcoming["opponent"]))))
        tips: dict = {}
        for tm, op, t0 in zip(upcoming["team"], upcoming["opponent"], upcoming["t0"]):
            k_ = frozenset((tm, op))
            if not pd.isna(t0) and (k_ not in tips or t0 < tips[k_]):
                tips[k_] = t0
        mb = matchup_board(logs_version, CTX_KEY, dataclasses.astuple(s), players_t, POS_T) \
            if players_t else {}
        chips([(len(mb), "games tonight"),
               (n_started, "started, not shown") if n_started else None,
               ("", "Pace & matchup off in Settings") if not use_game_adj else None],
              tip="For each game: how fast it should be, how lopsided, where each defense "
                  "stands out, and which rotation players tonight's game moves most. Bars are "
                  "the change in points, rebounds and assists from pace, matchup and blowout "
                  "risk only (injuries are on the Injuries tab). Defensive matchups compare "
                  "what each defense allowed per possession to each position with the league; "
                  f"only {matchup.MATCHUP_BETA:.0%} of a matchup is applied to projections.")
        msearch = st.text_input("Find a team or player", key="match_search",
                                placeholder="e.g. SAS, Spurs, Wembanyama")
        far = pd.Timestamp("2100-01-01", tz="UTC")
        games_sorted = sorted(mb.items(), key=lambda kv: (tips.get(kv[0], far), kv[1]["teams"]))
        if msearch:
            terms = [x.strip().lower() for x in msearch.split(",") if x.strip()]
            def hit(g):
                hay = " ".join([*g["teams"], *(inj_mod.TEAM_NAMES.get(x, x) for x in g["teams"]),
                                *(r["player"] for r in g["rows"])]).lower()
                return any(x in hay for x in terms)
            games_sorted = [kv for kv in games_sorted if hit(kv[1])]
        if not games_sorted:
            st.info("No games match." if msearch else "No upcoming games with enough data.")
        grid = st.columns(2)
        for i, (key, g) in enumerate(games_sorted):
            a, b = g["teams"]
            with grid[i % 2].container(border=True):
                st.markdown(f"#### {inj_mod.TEAM_NAMES.get(a, a)} vs {inj_mod.TEAM_NAMES.get(b, b)}")
                tip = tips.get(key)
                when = (f"{tip.tz_convert('America/Los_Angeles'):%I:%M %p}".lstrip("0") + " PT · "
                        if tip is not None and not pd.isna(tip) else "")
                st.caption(f"{when}{a} vs {b}")
                pace_rel = g["pace"] / g["league_pace"] - 1
                fav, gap = (a, g["gap"]) if g["gap"] >= 0 else (b, -g["gap"])
                trim = matchup.BLOWOUT_BETA * gap / 10
                c1, c2 = st.columns(2)
                c1.metric("Expected pace", f"{g['pace']:.1f}", f"{pace_rel:+.1%} vs league",
                          delta_color="off", delta_arrow="off",
                          help="Possessions per 48 minutes expected tonight, from both teams' "
                               "recent pace. Faster games mean more shots, rebounds and "
                               "assists for everyone.")
                c2.metric("Mismatch", f"{fav} +{gap:.1f}", f"starters {-trim:+.1%}",
                          delta_color="off", delta_arrow="off",
                          help="Gap between the two teams' recent point differentials. The "
                               "bigger it is, the likelier a blowout, so players projected for "
                               "28+ minutes are trimmed.")
                lines_ = []
                for team, opp in ((a, b), (b, a)):
                    for d, what in g["notes"].get(team, []):
                        lines_.append(f"- {opp} allows **{d:+.0%}** {what} → helps {team}"
                                      if d > 0 else
                                      f"- {opp} allows **{d:+.0%}** {what} → hurts {team}")
                if lines_:
                    st.markdown('<div class="ib-label">Defensive matchups</div>',
                                unsafe_allow_html=True)
                    st.markdown("\n".join(lines_))
                if g["rows"]:
                    st.markdown('<div class="ib-label">Most affected players</div>',
                                unsafe_allow_html=True)
                    st.vega_lite_chart(spec=matchup_chart(g["rows"]), width="stretch")
                else:
                    st.caption("Nobody's projection moves by 0.1 or more.")


# ---------------------------------------------------------------- tab: tracker
with tab_track:
    if not st.session_state.get("deduped"):
        removed = tracker.remove_duplicates()
        st.session_state.deduped = True
        if removed:
            st.toast(f"Removed {removed} duplicate lineup{'s' if removed != 1 else ''} from the Tracker.")

    if st.session_state.get("toast"):
        st.toast(st.session_state.pop("toast"))

    saved, saved_legs = tracker.load_history()
    if saved.empty:
        st.info("No saved lineups yet. Save some from the Lineups tab.")
    else:
        graded = graded_legs(saved_legs)
        results = tracker.grade_lineups(saved, graded, POWER, FLEX)
        done = results.dropna(subset=["profit"])
        m = st.columns(5)
        m[0].metric("Lineups graded", f"{len(done)} / {len(results)}")
        # each distinct leg once, however many lineups it was in
        uniq = graded.drop_duplicates(["player", "stat", "line", "side", "game_date"])
        decided = uniq[uniq["result"].isin(["hit", "miss"])] if "result" in uniq else uniq.iloc[0:0]
        n_right = int((decided["result"] == "hit").sum())
        m[1].metric("Leg accuracy", f"{n_right} / {len(decided)}",
                    help="Distinct legs that hit, out of distinct legs decided. A leg used in "
                         "several lineups counts once. Pushes, players who didn't play and "
                         "unfinished games aren't counted"
                         + (f" ({n_right / len(decided):.1%} right)." if len(decided) else "."))
        m[2].metric("Staked", f"${done['stake'].sum():,.0f}",
                    help="Total stake on graded lineups, refunds included. Lineups still "
                         "waiting on games aren't counted yet.")
        m[3].metric("Profit", money(done["profit"].sum()),
                    help="Net: everything returned minus everything staked, on graded lineups.")
        m[4].metric("Model expected",
                    money((done["model_ev"] * done["stake"] - done["stake"]).sum()))

        with st.expander("Are the probabilities right?"):
            st.caption("If legs the model calls 60% only hit 53%, it's overconfident: raise "
                       "the shrink or trust-in-line settings. You need a few hundred graded "
                       "legs before this means much.")
            cal = tracker.calibration(graded)
            st.dataframe(cal.assign(predicted=cal["predicted"].map(pct),
                                    actual=cal["actual"].map(pct)), hide_index=True)

        for day, day_df in sorted(results.groupby("day"), key=lambda x: x[0], reverse=True):
            st.markdown(f"#### {nice_day(day)}")
            day_done = day_df.dropna(subset=["profit"])
            summary = f"{len(day_df)} lineup{'s' if len(day_df) != 1 else ''} · " \
                      f"${day_df['stake'].sum():,.0f} staked"
            if len(day_done):
                summary += f" · {money(day_done['profit'].sum())}"
            if len(day_done) < len(day_df):
                summary += f" · {len(day_df) - len(day_done)} pending"
            st.caption(summary)
            table = day_df.set_index("id")[
                ["entry", "payout", "stake", "to_win", "model_ev", "result", "returned",
                 "profit", "legs"]]
            table.insert(0, "delete", False)
            outcome = day_df.set_index("id")
            row_css = [lineup_color(outcome.loc[i]) for i in table.index]
            styled = table.style.apply(
                lambda df: pd.DataFrame([[c] * df.shape[1] for c in row_css],
                                        index=df.index, columns=df.columns), axis=None)
            edited = st.data_editor(
                styled,
                hide_index=True,
                width="stretch",
                disabled=[c for c in table.columns if c != "delete"],
                column_config={
                    "delete": st.column_config.CheckboxColumn(
                        " ", width=36, help="Tick to delete, then click the Delete button below"),
                    "entry": st.column_config.TextColumn("Entry", width="medium"),
                    "payout": st.column_config.TextColumn("Payout", width="medium",
                                                          help="Multiplier(s) for this entry"),
                    "stake": st.column_config.NumberColumn("Stake", format="$%.0f", width="small"),
                    "to_win": st.column_config.NumberColumn("To win", format="$%.0f",
                                                            width="small",
                                                            help="Most this entry can return"),
                    "model_ev": st.column_config.NumberColumn("Model EV", format="%.2fx",
                                                              width="small"),
                    "result": st.column_config.TextColumn(
                        "Result", width="medium",
                        help="Hits out of decided legs. Pushes/DNPs are removed and the entry "
                             "is paid at the smaller size."),
                    "returned": st.column_config.NumberColumn("Returned", format="$%.2f",
                                                              width="small"),
                    "profit": st.column_config.NumberColumn("Profit", format="$%.2f",
                                                            width="small"),
                    "legs": st.column_config.TextColumn("Legs", width="large"),
                },
                key=f"track_{day}_{'_'.join(map(str, table.index))}",
            )
            to_delete = edited.index[edited["delete"]].tolist()
            if to_delete:
                n = len(to_delete)
                if st.button(f"Delete {n} selected lineup{'s' if n != 1 else ''} "
                             f"from {nice_day(day)}", key=f"del_{day}", type="primary",
                             help="Permanently removes them from the Tracker."):
                    tracker.delete_lineups(to_delete)
                    st.session_state.toast = f"Deleted {n} lineup{'s' if n != 1 else ''}."
                    st.rerun()
        legend([("rgb(52, 245, 160)", "all hit"), ("rgb(170, 230, 70)", "one miss"),
                ("rgb(255, 196, 61)", "half or more hit"), ("rgb(255, 82, 120)", "under half"),
                ("rgb(150, 160, 180)", "refunded")],
               tip="Pushes and DNPs are removed and the entry is paid at the smaller size, as "
                   "PrizePicks does (a 6-pick Power with 2 pushes pays as a 4-pick Power). "
                   "Fewer than 2 legs left = stake refunded. A lineup stays pending until its "
                   "day is over and you've clicked Update NBA stats. To remove a lineup, tick "
                   "its box; a delete button appears under that day.")

# ---------------------------------------------------------------- tab: history
RESULT_COLORS = {
    "hit": "background-color: rgba(52, 245, 160, 0.26)",
    "miss": "background-color: rgba(255, 82, 120, 0.28)",
    "push": "background-color: rgba(77, 150, 255, 0.30)",
}
GREY = "background-color: rgba(150, 160, 180, 0.08); color: #C4CBD6"

with tab_hist:
    days = history.saved_days()
    if not days:
        st.info("No saved picks yet. Every line rated on the Lines & legs tab is saved here "
                "automatically, one copy per day.")
    else:
        h1, h3, h2, h4 = st.columns([1, 1.4, 1.8, 0.8], vertical_alignment="bottom")
        picked = h1.date_input("Day", value=pd.Timestamp(days[0]).date(),
                               min_value=pd.Timestamp(days[-1]).date(),
                               max_value=pd.Timestamp(days[0]).date(), format="MM/DD/YYYY")
        day = pd.Timestamp(picked).strftime("%Y-%m-%d")
        hsearch = h2.text_input("Filter players or stats", key="hist_search",
                                placeholder="e.g. Jokic, Rebounds")
        lo_h, hi_h = h3.slider("Count legs rated between", 50, 90, (55, 90), 1,
                               format="%d%%", key="hist_range",
                               help="Accuracy only counts legs the model rated in this range. "
                                    "Others stay in the table, uncolored. At the far right "
                                    "there's no upper limit.")
        min_hist = lo_h / 100
        max_hist = 1.0 if hi_h >= 90 else hi_h / 100
        rng = f"{lo_h}%+" if hi_h >= 90 else f"{lo_h}–{hi_h}%"
        in_range = lambda p: (p >= min_hist) & (p <= max_hist)
        hist_all = h4.checkbox("All lines", value=False, key="hist_all",
                               help="Off (default): standard lines only, like the other days. "
                                    "On: also goblins and demons (saved from Nov 15 on); a big "
                                    "table scrolls more slowly.")
        graded, complete = history.load_day(day, logs, grade=lambda d, _l: graded_legs(d))
        if not hist_all and "odds_type" in graded:
            graded = graded[graded["odds_type"].fillna("standard") == "standard"]

        if graded.empty:
            st.info(f"No saved picks for {nice_day(day)}. Days with picks: "
                    + ", ".join(nice_day(d) for d in days[:7]) + ("…" if len(days) > 7 else ""))
        else:
            st.markdown(f"#### {nice_day(day)}")
            counted = graded[in_range(graded["prob"])]
            hits, decided = history.accuracy(counted)
            counts = counted["result"].value_counts()
            # games that day (from the saved legs) and how many are final so far
            done_teams = tracker.final_teams(logs, day)
            games = {frozenset((t, o)) for t, o in zip(graded["team"], graded["opponent"])
                     if isinstance(t, str) and isinstance(o, str)}
            n_final = sum(1 for g_ in games if g_ & done_teams)
            m = st.columns(4)
            if decided:
                m[0].metric(f"Accuracy ({rng})", f"{hits / decided:.1%}",
                            help=f"Share of legs rated {rng} that the model "
                                 "got right. Pushes and players who didn't play aren't counted.")
                m[1].metric("Correct", f"{hits} of {decided}")
                m[2].metric("Model expected", f"{counted.loc[counted['result'].isin(['hit', 'miss']), 'prob'].mean():.1%}",
                            help="Average probability the model gave those same legs. Accuracy "
                                 "close to this means the model was well calibrated.")
                m[3].metric("Legs counted", f"{len(counted)} of {len(graded)}",
                            help=f"Legs rated {rng}, out of all saved legs "
                                 "this day.")
                extra = [f"{counts.get(k, 0)} {label}" for k, label in
                         (("push", "pushes"), ("dnp", "didn't play")) if counts.get(k, 0)]
                if extra:
                    st.caption(" · ".join(extra) + " (not counted)")
                if not complete:
                    st.caption(f"**Live:** {n_final} of {len(games)} games final. Each game's legs "
                               "are graded as soon as it ends; click **Update NBA stats** to pull "
                               "in newly finished games.")
            elif complete:
                m[0].metric(f"Accuracy ({rng})", "–")
                m[1].metric("Legs counted", f"{len(counted)} of {len(graded)}")
                st.caption(f"No decided legs rated {rng}. Widen the range.")
            else:
                m[0].metric(f"Accuracy ({rng})", "–")
                m[1].metric("Legs counted", f"{len(counted)} of {len(graded)}")
                st.caption(f"No results yet: {n_final} of {len(games)} games final. Each game's "
                           "legs are graded as soon as it ends; click **Update NBA stats** to pull "
                           "in newly finished games.")

            view = graded.copy()
            if hsearch:
                terms = [t.strip().lower() for t in hsearch.split(",") if t.strip()]
                hay = (view["player"] + " " + view["stat"]).str.lower()
                view = view[hay.apply(lambda h: any(t in h for t in terms))]
            view = view[["player", "team", "opponent", "stat", "line", "odds_type", "side",
                         "prob", "p_book",
                         "p_model", "projection", "actual", "result"]].reset_index(drop=True)

            def color_row(row):
                counts_toward = bool(in_range(row["prob"]))
                style = RESULT_COLORS.get(row["result"], GREY) if counts_toward else GREY
                return [style] * len(row)

            blank = lambda f: (lambda x: "" if x is None or pd.isna(x) else f(x))
            shown = pd.DataFrame({
                "player": view["player"],
                "team": view["team"].map(blank(str)),
                "opponent": view["opponent"].map(blank(str)),
                "stat": view["stat"],
                "line": view["line"].map(blank(lambda x: f"{x:g}")),
                "odds_type": view["odds_type"].fillna("standard"),
                "side": view["side"],
                "prob": view["prob"].map(blank(lambda x: f"{x:.1%}")),
                "p_book": view["p_book"].map(blank(lambda x: f"{x:.1%}")),
                "p_model": view["p_model"].map(blank(lambda x: f"{x:.1%}")),
                "projection": view["projection"].map(blank(lambda x: f"{x:.1f}")),
                "actual": view["actual"].map(blank(lambda x: f"{x:g}")),
                "result": view["result"].replace({"dnp": "didn't play"}),
            })
            # one style per row, worked out in a single pass (same colors as color_row)
            row_styles = [color_row(r)[0] for _, r in view[["prob", "result"]].iterrows()]
            styled = shown.style.apply(
                lambda df: pd.DataFrame([[s] * df.shape[1] for s in row_styles],
                                        index=df.index, columns=df.columns), axis=None)
            legend([("rgb(52, 245, 160)", "right"), ("rgb(255, 82, 120)", "wrong"),
                    ("rgb(77, 150, 255)", "push"),
                    ("rgb(150, 160, 180)", "outside range, pending or DNP")],
                   tip=f"Colors apply to legs rated {rng}. One copy per day: re-loading the "
                       "board updates a pick instead of adding another.")
            st.dataframe(
                styled, hide_index=True, width="stretch", height=720,
                column_config={
                    "player": st.column_config.TextColumn("Player", width="medium"),
                    "team": st.column_config.TextColumn("Team", width="small"),
                    "opponent": st.column_config.TextColumn("Opp", width="small"),
                    "stat": st.column_config.TextColumn("Stat", width="medium"),
                    "line": st.column_config.TextColumn("Line", width="small"),
                    "odds_type": st.column_config.TextColumn("Type", width="small"),
                    "side": st.column_config.TextColumn("Pick", width="small"),
                    "prob": st.column_config.TextColumn("Prob", width="small"),
                    "p_book": st.column_config.TextColumn("Books", width="small"),
                    "p_model": st.column_config.TextColumn("Model", width="small"),
                    "projection": st.column_config.TextColumn("Proj", width="small"),
                    "actual": st.column_config.TextColumn("Actual", width="small"),
                    "result": st.column_config.TextColumn("Result", width="small"),
                },
            )

# ---------------------------------------------------------------- tab: quantitative model
with tab_math:
    math_tab.render(s, POWER, FLEX, use_inj_adj, use_game_adj)


# ---------------------------------------------------------------- sidebar: at a glance
# written last so it can use what the tabs worked out (it shows below the buttons)
side_label("At a glance")
glance = []   # (label, value, detail line under it)
_b = st.session_state.get("lines")
if _b is not None and not _b.empty:
    _t0 = pd.to_datetime(_b["start_time"], errors="coerce", utc=True)
    _up = _b[~(_t0 <= pd.Timestamp.now(tz="UTC")).to_numpy()]
    _games = {frozenset(x) for x in zip(_up["team"], _up["opponent"])
              if isinstance(x[0], str) and isinstance(x[1], str)}
    _meta = st.session_state.get("board_meta") or {}
    glance.append(("Board", f"{len(_games)} game{'s' if len(_games) != 1 else ''}",
                   f"{len(_up):,} lines"
                   + (f" · loaded {clock(_meta['saved_at'])}" if _meta.get("saved_at") else "")))
    _sel = st.session_state.get("selected_legs")
    if _sel is not None:
        glance.append(("Picks", f"{len(_sel)} legs", ""))
else:
    glance.append(("Board", "not loaded", ""))
_odds = odds_mod.load_cached_odds()
glance.append(("Odds", f"{len(_odds):,} lines" if not _odds.empty
               else ("none loaded" if odds_mod.load_key() else "no API key"), ""))
if "results" in globals() and results is not None and not results.empty:
    _done = results.dropna(subset=["profit"])
    _today = pd.Timestamp.now().strftime("%Y-%m-%d")
    _td = results[results["day"].astype(str) == _today]
    _sub = ""
    if len(_td):
        _tdd = _td.dropna(subset=["profit"])
        _sub = (f"Today: {len(_td)} lineups"
                + (f", {money(_tdd['profit'].sum())}" if len(_tdd) else "")
                + (f", {len(_td) - len(_tdd)} pending" if len(_tdd) < len(_td) else ""))
    glance.append(("Tracker", money(_done["profit"].sum()), _sub or "all time"))
try:
    for _d in history.saved_days():
        if tracker.day_complete(_d, logs):
            _g, _ = history.load_day(_d, logs, grade=lambda d_, _l: graded_legs(d_))
            _c = _g[(_g["prob"] >= 0.55)]
            _h, _n = history.accuracy(_c)
            if _n:
                glance.append(("History", f"{_h / _n:.1%} right",
                               f"{pd.Timestamp(_d):%b} {pd.Timestamp(_d).day} · {_h}/{_n} legs "
                               "at 55%+"))
            break
except Exception:
    pass
import html as _html
st.sidebar.markdown(
    '<div class="glance">' + "".join(
        f'<div class="g-row"><span class="g-label">{_html.escape(lab)}</span>'
        f'<span class="g-value">{_html.escape(val)}</span></div>'
        + (f'<div class="g-sub">{_html.escape(sub)}</div>' if sub else "")
        for lab, val, sub in glance) + "</div>", unsafe_allow_html=True)
