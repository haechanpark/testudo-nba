"""Testudo: PrizePicks NBA lineup builder.  Run with:  streamlit run app.py"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import config
import data
import history
import lines as lines_mod
import lineups as lu_mod
import model
import odds as odds_mod
import tracker

ASSETS = Path(__file__).resolve().parent / "assets"

# 230 = starting sidebar width in pixels (it can still be dragged or collapsed)
st.set_page_config(page_title="Testudo", page_icon=str(ASSETS / "favicon.png"),
                   layout="wide", initial_sidebar_state=230)
# logo at the top of the sidebar (hidden with the sidebar when it's collapsed)
st.logo(str(ASSETS / "logo.png"), size="large")

st.markdown("""
<style>
/* compact sidebar: no fixed width, so the page expands when it's collapsed */
[data-testid="stSidebarHeader"] { height: auto; min-height: 0; padding: 0.6rem 0.75rem 0 0.75rem;
                                  margin-bottom: 0; position: relative; justify-content: center; }
/* logo centered; collapse arrow pinned to the right so it doesn't push the logo */
[data-testid="stSidebarHeader"] > div:first-child { flex: 1; display: flex; justify-content: center; }
[data-testid="stSidebarCollapseButton"] { position: absolute; right: 0.6rem; top: 0.6rem; }
/* the logo leaves with the sidebar when it's collapsed */
[data-testid="stHeaderLogo"] { display: none !important; }
[data-testid="stLogoSpacer"] { height: 0; }
/* logo: a little larger, with breathing room below it */
[data-testid="stSidebarLogo"], [data-testid="stHeaderLogo"] { height: 2.6rem !important; width: auto !important; }
[data-testid="stSidebarHeader"] { margin-bottom: 0.9rem !important; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 0 1rem 1rem 1rem; }
.side-label.first { margin-top: 0; }
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] button { font-size: 0.82rem !important; }
section[data-testid="stSidebar"] [data-testid="stExpander"] details { border: none; }
section[data-testid="stSidebar"] [data-testid="stExpander"] summary { padding-left: 0; }
.side-label { font-size: 0.68rem; letter-spacing: 0.14em; text-transform: uppercase;
              color: #7FE9FF; font-weight: 600; margin: 0.9rem 0 0.35rem 0; text-align: center; }
/* bright text everywhere: captions, labels, help icons, placeholders */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #DCE2EC !important; opacity: 1 !important; }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label { color: #F5F7FA !important; }
[data-testid="stTooltipIcon"] svg, [data-testid="stTooltipHoverTarget"] svg { color: #DCE2EC !important; stroke: #DCE2EC; }
input::placeholder, textarea::placeholder { color: #A9B3C4 !important; opacity: 1 !important; }
[data-testid="stExpander"] summary p { color: #F5F7FA !important; }
button[data-baseweb="tab"] p { color: #E9EDF3; }
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label { color: #F5F7FA; }
/* keep disabled controls visibly dimmed */
label:has(input:disabled) p, label:has(input:disabled) { color: #7F8896 !important; }
/* secondary buttons: accent outline that lights up on hover */
/* buttons: a fill slides in from the left on hover */
button[data-testid="stBaseButton-secondary"] { border-color: rgba(77, 225, 255, 0.45) !important;
    background-image: linear-gradient(rgba(77, 225, 255, 0.18), rgba(77, 225, 255, 0.18));
    background-repeat: no-repeat; background-position: left center; background-size: 0% 100%;
    transition: background-size 0.3s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.2s, color 0.2s; }
button[data-testid="stBaseButton-secondary"]:hover { border-color: #4DE1FF !important;
    background-size: 100% 100%; color: #4DE1FF !important; }
button[data-testid="stBaseButton-secondary"]:hover p { color: #4DE1FF !important; }
button[data-testid="stBaseButton-secondary"]:active { filter: brightness(0.85); }
/* tabs: bright active tab */
button[data-baseweb="tab"][aria-selected="true"] p { color: #4DE1FF !important; font-weight: 600; }
[data-baseweb="tab-highlight"] { background-color: #4DE1FF !important; }
/* use the full width of the screen */
.block-container { padding-top: 2.2rem; padding-left: 2rem; padding-right: 2rem; max-width: 100%; }
.brand { font-family: 'Geist', sans-serif; font-weight: 700; font-size: 2rem;
         letter-spacing: -0.02em; margin: 0 0 0.4rem 0; }
.brand span { color: #4DE1FF; text-shadow: 0 0 14px rgba(77, 225, 255, 0.7); }
[data-testid="stMetricValue"] { color: #FFFFFF; }
[data-testid="stMetricLabel"] p { color: #DCE2EC !important; }
[data-testid="stMetricValue"] { font-family: 'Geist', sans-serif; font-weight: 600;
                                letter-spacing: -0.02em; }
/* dark text on the bright accent so primary buttons stay readable */
button[kind="primary"], button[data-testid="stBaseButton-primary"] { color: #04121A !important;
    background-image: linear-gradient(rgba(255, 255, 255, 0.28), rgba(255, 255, 255, 0.28));
    background-repeat: no-repeat; background-position: left center; background-size: 0% 100%;
    transition: background-size 0.3s cubic-bezier(0.22, 1, 0.36, 1); }
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover { background-size: 100% 100%; }
button[kind="primary"]:active, button[data-testid="stBaseButton-primary"]:active { filter: brightness(0.9); }
button[kind="primary"] p, button[data-testid="stBaseButton-primary"] p { color: #04121A !important; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
@st.cache_data(show_spinner=False)
def get_logs() -> pd.DataFrame:
    return data.load_game_logs()


@st.cache_data(show_spinner="Building lineups...", max_entries=20)
def cached_lineups(sel, n_picks, payouts, n_lineups, pool_size, per_player, max_game, min_new):
    return lu_mod.build_lineups(sel, n_picks, payouts, n_lineups, pool_size,
                                per_player, max_game, min_new)


def money(x):
    return f"-${abs(x):,.2f}" if x < 0 else f"+${x:,.2f}"


def pct(x):
    return None if x is None or pd.isna(x) else f"{x:.1%}"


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
st.sidebar.caption(f"Last updated {data.logs_last_updated() or 'never'}")

side_label("Sportsbook odds")
saved_key = odds_mod.load_key()
with st.sidebar.expander("API key" + (" ✓" if saved_key else ""), expanded=not saved_key):
    st.caption("Free key from the-odds-api.com (500 credits/month).")
    key_in = st.text_input("The Odds API key", value=saved_key, type="password",
                           label_visibility="collapsed", placeholder="API key")
    if st.button("Save key", width="stretch") and key_in.strip():
        odds_mod.save_key(key_in)
        st.rerun()

side_label("Settings")
with st.sidebar.expander("Model"):
    s = model.Settings(
        half_life=st.slider("Recency half-life (games)", 3, 40, config.HALF_LIFE_GAMES,
                            help="Lower = recent games count more."),
        minutes_half_life=st.slider("Minutes half-life (games)", 1, 20, config.MINUTES_HALF_LIFE,
                                    help="How fast projected minutes react to a role change."),
        prev_season_weight=st.slider("Last season weight", 0.0, 1.0, config.PREV_SEASON_WEIGHT, 0.05,
                                     help="0.25 = last season's games count a quarter as much."),
        line_weight=st.slider("Trust in the line", 0.0, 0.9, config.LINE_WEIGHT, 0.05,
                              help="Blend the projection toward the PrizePicks line. The line "
                                   "knows about injuries and news; this model doesn't."),
        book_weight=st.slider("Trust in sportsbooks", 0.0, 1.0, config.BOOK_WEIGHT, 0.05,
                              help="When sportsbook odds are loaded: 0.7 = 70% books, 30% model."),
        shrink=st.slider("Shrink toward 50%", 0.0, 0.8, config.SHRINK, 0.05,
                         help="Simple models are overconfident. Lower it only once the "
                              "Tracker shows well-calibrated probabilities."),
        min_games=st.slider("Minimum games", 3, 30, config.MIN_GAMES),
    )

with st.sidebar.expander("Payouts"):
    st.caption("Check against your entry screen; they vary by state.")
    power_txt = st.text_area("Power", json.dumps(config.POWER_PAYOUTS), height=90)
    flex_txt = st.text_area("Flex", json.dumps(config.FLEX_PAYOUTS), height=130)
    try:
        to_int = lambda d: {int(k): {int(h): float(m) for h, m in v.items()} for k, v in d.items()}
        POWER, FLEX = to_int(json.loads(power_txt)), to_int(json.loads(flex_txt))
    except Exception:
        st.error("Couldn't read payouts; using defaults.")
        POWER, FLEX = config.POWER_PAYOUTS, config.FLEX_PAYOUTS

logs = get_logs()

st.markdown('<div class="brand">Testudo<span>.</span></div>', unsafe_allow_html=True)
if logs.empty:
    st.warning("No NBA stats yet. Click **Update NBA stats** in the sidebar (about a minute).")

tab_legs, tab_lineups, tab_player, tab_track, tab_hist = st.tabs(
    ["Lines & legs", "Lineups", "Player lookup", "Tracker", "History"])

# ---------------------------------------------------------------- tab 1: lines
with tab_legs:
    lines_df = st.session_state.get("lines")
    with st.expander("Load tonight's lines", expanded=lines_df is None):
        c1, c2, c3 = st.columns([1, 2, 1.3])
        with c1:
            if st.button("Fetch PrizePicks board", type="primary",
                         help="Unofficial feed: it may fail or change without notice."):
                try:
                    st.session_state.lines = lines_mod.fetch_prizepicks_nba()
                    st.rerun()
                except Exception as exc:
                    st.error(f"{exc}\n\nPaste the lines instead.")
            up = st.file_uploader("Or upload a CSV (player, stat, line)", type="csv")
            if up is not None:
                st.session_state.lines = lines_mod.parse_lines_text(up.getvalue().decode("utf-8"))
        with c2:
            pasted = st.text_area("Or paste lines (CSV: player,stat,line)",
                                  placeholder=lines_mod.SAMPLE_CSV, height=130)
            if st.button("Use pasted lines"):
                try:
                    st.session_state.lines = lines_mod.parse_lines_text(pasted)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Couldn't read that: {exc}")
            st.caption("Stat names must match PrizePicks: " + ", ".join(config.STAT_MAP))
        with c3:
            st.markdown("**Sportsbook odds**")
            pp_stats = set(lines_df["stat"]) if lines_df is not None else set()
            default_stats = [x for x in odds_mod.DEFAULT_MARKETS if not pp_stats or x in pp_stats]
            odds_stats = st.multiselect("Stats", list(odds_mod.MARKETS), default=default_stats,
                                        help="Each stat costs 1 credit per game.")
            n_games = (max(1, lines_df["team"].nunique() // 2)
                       if lines_df is not None and "team" in lines_df else 10)
            st.caption(f"About {n_games * len(odds_stats)} credits "
                       f"({n_games} games × {len(odds_stats)} stats).")
            if st.button("Fetch sportsbook odds", disabled=not odds_mod.load_key()
                         or lines_df is None or not odds_stats,
                         help="Load PrizePicks lines and save an API key first."):
                status = st.empty()
                try:
                    dates = {model.game_date_et(t) for t in lines_df["start_time"]}
                    games = odds_mod.list_games(odds_mod.load_key(), dates)
                    res = odds_mod.fetch_odds(odds_mod.load_key(), games, odds_stats,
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
    if lines_df is not None and not lines_df.empty and not logs.empty:
        dates = {model.game_date_et(t) for t in lines_df["start_time"]}
        cached = odds_mod.load_cached_odds()
        if not cached.empty:
            cached = cached[cached["commence_time"].map(model.game_date_et).isin(dates)]
        quotes = odds_mod.fair_quotes(cached) if not cached.empty else None

        f1, f2, f3, f4 = st.columns([2, 1.3, 1.5, 2.5])
        min_prob = f1.slider("Auto-select legs at or above", 0.50, 0.75, 0.57, 0.005,
                             help="A 4-pick Power needs about 56.2% per leg to break even; "
                                  "6-pick Flex about 54.2%.")
        only_std = f2.checkbox("Standard lines only", value=True,
                               help="Demons and goblins pay differently, so they're skipped.")
        need_books = f3.checkbox("Require sportsbook odds", value=quotes is not None,
                                 disabled=quotes is None,
                                 help="Only auto-select legs the sportsbooks also price.")
        search = f4.text_input("Filter players or stats", placeholder="e.g. Jokic, Rebounds")

        use_lines = lines_df[lines_df["odds_type"] == "standard"] if only_std else lines_df
        legs = model.evaluate_lines(use_lines, logs, s, quotes)
        if "prob" in legs.columns:
            rated, skipped = legs[legs["prob"].notna()], legs[legs["prob"].isna()]
        else:
            rated, skipped = legs.iloc[0:0], legs

        # keep one copy of every rated line per day for the History tab
        if not rated.empty:
            sig = int(pd.util.hash_pandas_object(
                rated[["player", "stat", "line", "side", "prob"]], index=False).sum())
            if st.session_state.get("snapshot_sig") != sig:
                history.save_snapshot(rated)
                st.session_state.snapshot_sig = sig

        if rated.empty:
            st.warning("None of these lines matched a player with enough games. "
                       "Check the skipped list below, or update NBA stats.")
            st.session_state.selected_legs = None
        else:
            auto = rated["prob"] >= min_prob
            if need_books:
                auto &= rated["books"].fillna(0) > 0
            view = rated.copy()
            view.insert(0, "use", auto)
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
            for c in ("team", "opponent"):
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
            st.caption(f"{int(auto.sum())} of {len(rated)} legs selected · {with_books} have "
                       f"sportsbook odds{odds_age}. Re-fetch odds close to game time; lines "
                       "move. Untick any leg affected by news the stats don't "
                       "know about yet (injuries, minutes limits).")

            cols = ["use", "player", "team", "opponent", "stat", "line", "side", "prob",
                    "p_book", "book_line", "books", "p_model", "projection", "sd", "proj_min",
                    "hit_l10", "hit_season", "games"]
            cols = [c for c in cols if c in view.columns]
            edited = st.data_editor(
                view[cols],
                hide_index=True,
                width="stretch",
                height=760,
                disabled=[c for c in cols if c != "use"],
                column_config={
                    "use": st.column_config.CheckboxColumn("Use", width="small"),
                    "player": st.column_config.TextColumn("Player", width="medium"),
                    "team": st.column_config.TextColumn("Team", width="small"),
                    "opponent": st.column_config.TextColumn("Opp", width="small"),
                    "stat": st.column_config.TextColumn("Stat", width="medium"),
                    "line": st.column_config.NumberColumn("Line", format="%.1f", width="small"),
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
                key=f"legs_editor_{len(view)}_{min_prob}_{search}",
            )
            # ticks apply to visible rows; hidden (filtered) rows keep the auto-selection
            chosen = auto.copy()
            chosen.loc[edited.index] = edited["use"].to_numpy() if len(edited) else []
            st.session_state.selected_legs = rated.loc[chosen].copy()

        if not skipped.empty:
            with st.expander(f"{len(skipped)} lines skipped"):
                st.dataframe(skipped[["player", "stat", "line", "note"]], hide_index=True,
                             width="stretch")
    elif lines_df is not None and lines_df.empty:
        st.info("No lines found.")

# ---------------------------------------------------------------- tab 2: lineups
with tab_lineups:
    sel = st.session_state.get("selected_legs")
    if sel is None or sel.empty:
        st.info("Load lines and tick some legs in **Lines & legs** first.")
    else:
        st.caption(f"{len(sel)} legs selected. Lineups assume legs are independent; "
                   "keep same-game legs limited.")
        st.subheader("Which entry type?")
        comp = lu_mod.compare_entry_types(sel["prob"].tolist(), POWER, FLEX)
        comp_view = comp.assign(**{
            "expected return": comp["expected return"].map(lambda x: f"{x:+.1%}"),
            "chance paid": comp["chance paid"].map(pct),
            "break-even per leg": comp["break-even per leg"].map(pct),
        })
        st.dataframe(comp_view, hide_index=True)
        st.caption("Uses your best legs for each size. Higher return usually means bigger "
                   "swings; Flex pays something far more often.")

        c1, c2, c3, c4 = st.columns(4)
        kind = c1.radio("Type", ["Power", "Flex"], horizontal=True)
        sizes = sorted((POWER if kind == "Power" else FLEX).keys())
        n_picks = c2.select_slider("Picks per lineup", sizes, value=6 if 6 in sizes else sizes[-1])
        n_lineups = int(c3.number_input("Lineups", 1, 30, 10))
        stake = c4.number_input("Stake per lineup ($)", 1.0, 1000.0, 10.0, 1.0)
        with st.expander("Diversification", expanded=True):
            d1, d2, d3, d4 = st.columns(4)
            per_player = int(d1.number_input(
                "Max lineups per player", 1, n_lineups, min(3, n_lineups),
                help=f"No player appears in more than this many of your {n_lineups} lineups."))
            n_players = sel["player"].nunique()
            pool_size = d2.slider("Leg pool", n_picks, max(n_picks, min(40, n_players)),
                                  max(n_picks, min(40, n_players)),
                                  help="How many of your best selected legs (one per player) "
                                       "the builder can use.")
            max_game = d3.slider("Max legs per game", 1, n_picks, min(2, n_picks))
            min_new = d4.slider("Min different legs between lineups", 1, n_picks, min(2, n_picks))
            need = -(-(n_lineups * n_picks) // per_player)
            st.caption(f"{n_lineups} lineups × {n_picks} picks with at most {per_player} per "
                       f"player needs at least {need} players; you have {n_players} selected.")

        payouts = (POWER if kind == "Power" else FLEX)[n_picks]
        built, report = cached_lineups(sel, n_picks, payouts, n_lineups, pool_size,
                                       per_player, max_game, min_new)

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
            st.caption(f"Each {n_picks}-pick {kind} pays **{pay_txt}**: a ${stake:,.0f} entry "
                       f"returns up to ${top_win:,.0f}.")
            grid = st.columns(2)
            for i, l in enumerate(built):
                with grid[i % 2].container(border=True):
                    st.markdown(f"**Lineup {i + 1}** · **{pay_txt}** · up to ${top_win:,.0f} · "
                                f"return {l.ev - 1:+.0%} · paid {l.p_paid:.1%} · "
                                f"all hit {l.p_all:.1%}")
                    st.dataframe(
                        l.legs[["player", "stat", "line", "side", "prob"]]
                        .assign(prob=lambda d: d["prob"].map(pct)),
                        hide_index=True, width="stretch")

            usage = pd.concat([l.legs for l in built]).groupby(["player", "stat", "side", "line"]) \
                .size().rename("lineups").reset_index().sort_values("lineups", ascending=False)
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

# ---------------------------------------------------------------- tab 3: player lookup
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

        proj = model.project(pl, stat, s, minutes_override=mins or None)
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
            st.caption(f"Probabilities blend the projection {s.line_weight:.0%} toward the line"
                       + (f"; {p_push:.1%} chance of an exact tie." if p_push > 0.001 else "."))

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
                strokeDash=[6, 4], color="#4DE1FF").encode(y="y:Q")
            st.altair_chart(bars + rule, width="stretch")
            st.caption(f"Last 20 games. Over {line:g} in {int(recent['over'].head(10).sum())} "
                       f"of last 10 and {int(recent['over'].sum())} of last 20.")

# ---------------------------------------------------------------- tab 4: tracker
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
        graded = tracker.grade_legs(saved_legs, logs)
        results = tracker.grade_lineups(saved, graded)
        done = results.dropna(subset=["profit"])
        m = st.columns(4)
        m[0].metric("Lineups graded", f"{len(done)} / {len(results)}")
        m[1].metric("Staked", f"${done['stake'].sum():,.0f}")
        m[2].metric("Profit", money(done["profit"].sum()))
        m[3].metric("Model expected",
                    money((done["model_ev"] * done["stake"] - done["stake"]).sum()))

        st.caption("To remove a lineup, tick Delete next to it and click the button "
                   "that appears under that day.")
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
            edited = st.data_editor(
                table,
                hide_index=True,
                width="stretch",
                disabled=[c for c in table.columns if c != "delete"],
                column_config={
                    "delete": st.column_config.CheckboxColumn("Delete", width="small",
                                                              help="Tick, then click Delete below"),
                    "entry": st.column_config.TextColumn("Entry", width="medium"),
                    "payout": st.column_config.TextColumn("Payout", width="medium",
                                                          help="Multiplier(s) for this entry"),
                    "stake": st.column_config.NumberColumn("Stake", format="$%.0f", width="small"),
                    "to_win": st.column_config.NumberColumn("To win", format="$%.0f",
                                                            width="small",
                                                            help="Most this entry can return"),
                    "model_ev": st.column_config.NumberColumn("Model EV", format="%.2fx",
                                                              width="small"),
                    "result": st.column_config.TextColumn("Result", width="small"),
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
        st.caption("'reduced' = a DNP or push dropped the lineup a size; check the payout "
                   "in the PrizePicks app.")

# ---------------------------------------------------------------- tab 5: history
RESULT_COLORS = {
    "hit": "background-color: rgba(52, 245, 160, 0.26)",
    "miss": "background-color: rgba(255, 82, 120, 0.28)",
}
GREY = "background-color: rgba(150, 160, 180, 0.08); color: #C4CBD6"

with tab_hist:
    days = history.saved_days()
    if not days:
        st.info("No saved picks yet. Every line rated on the Lines & legs tab is saved here "
                "automatically, one copy per day.")
    else:
        h1, h3, h2 = st.columns([1, 1.4, 1.8])
        picked = h1.date_input("Day", value=pd.Timestamp(days[0]).date(),
                               min_value=pd.Timestamp(days[-1]).date(),
                               max_value=pd.Timestamp(days[0]).date(), format="MM/DD/YYYY")
        day = pd.Timestamp(picked).strftime("%Y-%m-%d")
        hsearch = h2.text_input("Filter players or stats", key="hist_search",
                                placeholder="e.g. Jokic, Rebounds")
        min_hist = h3.slider("Count legs rated at or above", 50, 80, 55, 1,
                             format="%d%%", key="hist_min",
                             help="Accuracy only counts legs the model rated at least this "
                                  "likely. Legs below it stay in the table, uncolored.") / 100
        graded, complete = history.load_day(day, logs)

        if graded.empty:
            st.info(f"No saved picks for {nice_day(day)}. Days with picks: "
                    + ", ".join(nice_day(d) for d in days[:7]) + ("…" if len(days) > 7 else ""))
        else:
            st.markdown(f"#### {nice_day(day)}")
            counted = graded[graded["prob"] >= min_hist]
            hits, decided = history.accuracy(counted)
            counts = counted["result"].value_counts()
            m = st.columns(4)
            if complete and decided:
                m[0].metric(f"Accuracy ({min_hist:.0%}+)", f"{hits / decided:.1%}",
                            help=f"Share of legs rated {min_hist:.0%} or higher that the model "
                                 "got right. Pushes and players who didn't play aren't counted.")
                m[1].metric("Correct", f"{hits} of {decided}")
                m[2].metric("Model expected", f"{counted.loc[counted['result'].isin(['hit', 'miss']), 'prob'].mean():.1%}",
                            help="Average probability the model gave those same legs. Accuracy "
                                 "close to this means the model was well calibrated.")
                m[3].metric("Legs counted", f"{len(counted)} of {len(graded)}",
                            help=f"Legs rated {min_hist:.0%} or higher, out of all saved legs "
                                 "this day.")
                extra = [f"{counts.get(k, 0)} {label}" for k, label in
                         (("push", "pushes"), ("dnp", "didn't play")) if counts.get(k, 0)]
                if extra:
                    st.caption(" · ".join(extra) + " (not counted)")
            elif complete:
                m[0].metric(f"Accuracy ({min_hist:.0%}+)", "–")
                m[1].metric("Legs counted", f"{len(counted)} of {len(graded)}")
                st.caption(f"No decided legs rated {min_hist:.0%} or higher. Lower the slider.")
            else:
                m[0].metric(f"Accuracy ({min_hist:.0%}+)", "–")
                m[1].metric("Legs counted", f"{len(counted)} of {len(graded)}")
                st.caption("This day isn't finished. Results appear once the games are over and "
                           "you've clicked **Update NBA stats**.")

            view = graded.copy()
            if hsearch:
                terms = [t.strip().lower() for t in hsearch.split(",") if t.strip()]
                hay = (view["player"] + " " + view["stat"]).str.lower()
                view = view[hay.apply(lambda h: any(t in h for t in terms))]
            view = view[["player", "team", "opponent", "stat", "line", "side", "prob", "p_book",
                         "p_model", "projection", "actual", "result"]].reset_index(drop=True)

            def color_row(row):
                counts_toward = complete and row["prob"] >= min_hist
                style = RESULT_COLORS.get(row["result"], GREY) if counts_toward else GREY
                return [style] * len(row)

            blank = lambda f: (lambda x: "" if x is None or pd.isna(x) else f(x))
            shown = pd.DataFrame({
                "player": view["player"],
                "team": view["team"].map(blank(str)),
                "opponent": view["opponent"].map(blank(str)),
                "stat": view["stat"],
                "line": view["line"].map(blank(lambda x: f"{x:g}")),
                "side": view["side"],
                "prob": view["prob"].map(blank(lambda x: f"{x:.1%}")),
                "p_book": view["p_book"].map(blank(lambda x: f"{x:.1%}")),
                "p_model": view["p_model"].map(blank(lambda x: f"{x:.1%}")),
                "projection": view["projection"].map(blank(lambda x: f"{x:.1f}")),
                "actual": view["actual"].map(blank(lambda x: f"{x:g}")),
                "result": view["result"].replace({"dnp": "didn't play"}),
            })
            styled = shown.style.apply(
                lambda row: color_row(view.loc[row.name]), axis=1)
            st.dataframe(
                styled, hide_index=True, width="stretch", height=720,
                column_config={
                    "player": st.column_config.TextColumn("Player", width="medium"),
                    "team": st.column_config.TextColumn("Team", width="small"),
                    "opponent": st.column_config.TextColumn("Opp", width="small"),
                    "stat": st.column_config.TextColumn("Stat", width="medium"),
                    "line": st.column_config.TextColumn("Line", width="small"),
                    "side": st.column_config.TextColumn("Pick", width="small"),
                    "prob": st.column_config.TextColumn("Prob", width="small"),
                    "p_book": st.column_config.TextColumn("Books", width="small"),
                    "p_model": st.column_config.TextColumn("Model", width="small"),
                    "projection": st.column_config.TextColumn("Proj", width="small"),
                    "actual": st.column_config.TextColumn("Actual", width="small"),
                    "result": st.column_config.TextColumn("Result", width="small"),
                },
            )
            st.caption(f"Green = right, red = wrong, among legs rated {min_hist:.0%}+. Grey = below "
                       "the slider, not decided yet, a push, or didn't play. One copy per day: "
                       "re-loading the board updates a pick instead of adding another.")
