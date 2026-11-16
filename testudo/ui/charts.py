"""Chart specs, built once and cached as plain Vega-Lite dicts.

Altair validates every chart against the full Vega-Lite schema each time it is
converted, which costs ~30 ms a chart; the injury cards draw one per team on every
rerun. Building the spec with validate=False (after testing it renders the same)
and caching it by its inputs removes that cost.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

IB_STATS = (("Points", "PTS"), ("Rebounds", "REB"), ("Assists", "AST"))
IB_COLORS = ["#FF6B4A", "#34F5A0", "#FFC43D"]


def ib_spec(slack: list[dict]) -> dict:
    """Injury burden (IB) chart: who absorbs the missing production tonight."""
    return bars_spec(slack, "Gain", "Minutes", lambda b: f"{b['min_delta']:+.0f} min")


def matchup_spec(rows: list[dict]) -> dict:
    """Matchups chart: how tonight's pace, opponent and blowout risk move each player."""
    return bars_spec(rows, "Shift", "Why", lambda b: b.get("why", ""))


def bars_spec(slack: list[dict], value_title: str, note_title: str, note) -> dict:
    """One row per player, a bar per stat (points, rebounds, assists).

    Bars can go negative (e.g. a passer losing assists when the star he feeds is out).
    Positive labels sit at the end of their bar; negative labels sit just right of the
    zero line, so they never run into the bar or the player names on the left.
    """
    ib = pd.DataFrame([
        {"player": f"{b['player']} ({b['pos']})", "stat": lbl,
         "gain": round(b.get(k, 0.0), 1),
         "minutes": note(b)}
        for b in slack for k, lbl in IB_STATS
    ])
    order = [f"{b['player']} ({b['pos']})" for b in slack]
    gmin, gmax = float(ib["gain"].min()), float(ib["gain"].max())
    hi = max(gmax, 0.1) * 1.45 + 0.05          # room for the label after the longest bar
    if gmin < 0:
        # leave a margin past the most negative bar so it never touches the names
        lo = gmin - 0.08 * (hi - gmin) - 0.05
        hi = max(hi, 0.6 * (hi - lo))           # and room for labels right of zero
    else:
        lo = 0.0

    ib["label"] = ib["stat"] + " " + ib["gain"].map(lambda g: f"{g:+.1f}")
    ib["label_x"] = ib["gain"].clip(lower=0)  # negative labels start at zero

    tooltip = [alt.Tooltip("player:N", title="Player"),
               alt.Tooltip("stat:N", title="Stat"),
               alt.Tooltip("gain:Q", title=value_title, format="+.1f"),
               alt.Tooltip("minutes:N", title=note_title)]
    enc = dict(
        y=alt.Y("player:N", sort=order, title=None,
                scale=alt.Scale(domain=order, paddingInner=0.3, paddingOuter=0.1),
                axis=alt.Axis(labelLimit=170, labelFontSize=11, ticks=False, domain=False,
                              labelPadding=8)),
        yOffset=alt.YOffset("stat:N", scale=alt.Scale(domain=["PTS", "REB", "AST"],
                                                      paddingInner=0.2)),
    )
    xscale = alt.Scale(domain=[lo, hi], nice=False, zero=True)
    bars = alt.Chart(ib).mark_bar(cornerRadiusEnd=2).encode(
        **enc,
        x=alt.X("gain:Q", title=None, axis=None, scale=xscale),
        color=alt.Color("stat:N", sort=["PTS", "REB", "AST"],
                        scale=alt.Scale(domain=["PTS", "REB", "AST"], range=IB_COLORS),
                        legend=alt.Legend(orient="top", title=None, offset=4,
                                          labelFontSize=10, symbolSize=50)),
        tooltip=tooltip,
    )
    labels = alt.Chart(ib[ib["gain"].abs() >= 0.05]).mark_text(
        align="left", dx=4, fontSize=10, color="#DCE2EC").encode(
        **enc, x=alt.X("label_x:Q", scale=xscale), text="label:N", tooltip=tooltip)
    chart = bars + labels
    # ~50px per player keeps each stat's row taller than its 10px label
    chart = chart.properties(height=max(100, 50 * len(slack) + 34))
    return chart.to_dict(validate=False)
