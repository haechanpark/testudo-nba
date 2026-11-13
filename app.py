"""Barlay: PrizePicks NBA lineup builder.  Run with:  streamlit run app.py"""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

import config
import data
import lines as lines_mod
import lineups as lu_mod
import model
import tracker

# 230 = starting sidebar width in pixels (it can still be dragged or collapsed)
st.set_page_config(page_title="Barlay", layout="wide", initial_sidebar_state=230)

st.markdown("""
<style>
/* compact sidebar: no fixed width, so the page expands when it's collapsed */
[data-testid="stSidebarHeader"] { height: auto; min-height: 0; padding: 0.6rem 0.75rem 0 1rem;
                                  margin-bottom: 0; }
[data-testid="stLogoSpacer"] { height: 0; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 0 1rem 1rem 1rem; }
.side-label.first { margin-top: 0; }
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] button { font-size: 0.82rem !important; }
section[data-testid="stSidebar"] [data-testid="stExpander"] details { border: none; }
section[data-testid="stSidebar"] [data-testid="stExpander"] summary { padding-left: 0; }
.side-label { font-size: 0.68rem; letter-spacing: 0.12em; text-transform: uppercase;
              color: #8A90A0; margin: 0.9rem 0 0.35rem 0; }
/* use the full width of the screen */
.block-container { padding-top: 2.2rem; padding-left: 2rem; padding-right: 2rem; max-width: 100%; }
.brand { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 2rem;
         letter-spacing: -0.02em; margin: 0 0 0.4rem 0; }
.brand span { color: #7C6CFF; }
[data-testid="stMetricValue"] { font-family: 'Space Grotesk', sans-serif; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
@st.cache_data(show_spinner=False)
def get_logs() -> pd.DataFrame:
    return data.load_game_logs()


@st.cache_data(show_spinner="Building lineups...", max_entries=20)
def cached_lineups(sel, n_picks, payouts, n_lineups, pool_size, max_exp, max_game, min_new):
    return lu_mod.build_lineups(sel, n_picks, payouts, n_lineups, pool_size,
                                max_exp, max_game, min_new)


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

st.markdown('<div class="brand">Barlay<span>.</span></div>', unsafe_allow_html=True)
if logs.empty:
    st.warning("No NBA stats yet. Click **Update NBA stats** in the sidebar (about a minute).")

tab_legs, tab_lineups, tab_player, tab_track = st.tabs(
    ["Lines & legs", "Lineups", "Player lookup", "Tracker"])

# ---------------------------------------------------------------- tab 1: lines
with tab_legs:
    lines_df = st.session_state.get("lines")
    with st.expander("Load tonight's lines", expanded=lines_df is None):
        c1, c2 = st.columns([1, 2])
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

    lines_df = st.session_state.get("lines")
    if lines_df is not None and not lines_df.empty and not logs.empty:
        f1, f2, f3 = st.columns([2, 2, 3])
        min_prob = f1.slider("Auto-select legs at or above", 0.50, 0.75, 0.57, 0.005,
                             help="A 4-pick Power needs about 56.2% per leg to break even; "
                                  "6-pick Flex about 54.2%.")
        only_std = f2.checkbox("Standard lines only", value=True,
                               help="Demons and goblins pay differently, so they're skipped.")
        search = f3.text_input("Filter players or stats", placeholder="e.g. Jokic, Rebounds")

        use_lines = lines_df[lines_df["odds_type"] == "standard"] if only_std else lines_df
        legs = model.evaluate_lines(use_lines, logs, s)
        if "prob" in legs.columns:
            rated, skipped = legs[legs["prob"].notna()], legs[legs["prob"].isna()]
        else:
            rated, skipped = legs.iloc[0:0], legs

        if rated.empty:
            st.warning("None of these lines matched a player with enough games. "
                       "Check the skipped list below, or update NBA stats.")
            st.session_state.selected_legs = None
        else:
            view = rated.copy()
            view.insert(0, "use", view["prob"] >= min_prob)
            for c in ("prob", "hit_l10", "hit_season"):
                view[c] = view[c] * 100
            if search:
                terms = [t.strip().lower() for t in search.split(",") if t.strip()]
                hay = (view["player"] + " " + view["stat"] + " " + view["team"].fillna("")).str.lower()
                view = view[hay.apply(lambda h: any(t in h for t in terms))]
            st.caption(f"{int((rated['prob'] >= min_prob).sum())} of {len(rated)} legs at "
                       f"{min_prob:.1%}+. Untick any leg affected by news the stats don't "
                       "know about yet (injuries, minutes limits).")

            cols = ["use", "player", "team", "opponent", "stat", "line", "side", "prob",
                    "projection", "sd", "proj_min", "hit_l10", "hit_season", "games"]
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
            chosen = rated["prob"] >= min_prob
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
        with st.expander("Diversification"):
            d1, d2, d3, d4 = st.columns(4)
            pool_size = d1.slider("Leg pool", n_picks, 20, min(14, max(n_picks, len(sel))),
                                  help="How many of the best legs to combine.")
            max_exp = d2.slider("Max share per leg", 0.2, 1.0, 0.5, 0.05,
                                help="0.5 = no leg in more than half the lineups.")
            max_game = d3.slider("Max legs per game", 1, n_picks, min(2, n_picks))
            min_new = d4.slider("Min different legs between lineups", 1, n_picks, min(2, n_picks))

        payouts = (POWER if kind == "Power" else FLEX)[n_picks]
        built, report = cached_lineups(sel, n_picks, payouts, n_lineups, pool_size,
                                       max_exp, max_game, min_new)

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
            grid = st.columns(2)
            for i, l in enumerate(built):
                with grid[i % 2].container(border=True):
                    st.markdown(f"**Lineup {i + 1}** · return {l.ev - 1:+.0%} · "
                                f"paid {l.p_paid:.1%} · all hit {l.p_all:.1%}")
                    st.dataframe(
                        l.legs[["player", "stat", "line", "side", "prob"]]
                        .assign(prob=lambda d: d["prob"].map(pct)),
                        hide_index=True, width="stretch")

            exposure = pd.concat([l.legs for l in built]).groupby(["player", "stat", "side", "line"]) \
                .size().rename("lineups").reset_index().sort_values("lineups", ascending=False)
            with st.expander("Leg exposure"):
                st.dataframe(exposure, hide_index=True)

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
                color=alt.condition("datum.over", alt.value("#3DD68C"), alt.value("#F2545B")),
                tooltip=["GAME_DATE", "MATCHUP", "MIN", "value"],
            )
            rule = alt.Chart(pd.DataFrame({"y": [line]})).mark_rule(
                strokeDash=[6, 4], color="#E6E8EE").encode(y="y:Q")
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
                ["entry", "stake", "model_ev", "result", "returned", "profit", "legs"]]
            table.insert(0, "delete", False)
            edited = st.data_editor(
                table,
                hide_index=True,
                width="stretch",
                disabled=[c for c in table.columns if c != "delete"],
                column_config={
                    "delete": st.column_config.CheckboxColumn("Delete", width="small",
                                                              help="Tick, then click Delete below"),
                    "entry": st.column_config.TextColumn("Entry", width="small"),
                    "stake": st.column_config.NumberColumn("Stake", format="$%.0f", width="small"),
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
