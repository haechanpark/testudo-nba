"""The "Quantitative Model" tab: the whole calculation, step by step.

Numbers marked "live" are computed from the current sidebar settings and payout
tables, so this page always matches what the app is actually doing.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import adjust
import lineups as lu_mod
import model


def _h(title: str, sub: str = ""):
    st.markdown(f"### {title}")
    if sub:
        st.caption(sub)


def render(s: model.Settings, power: dict, flex: dict, use_inj_adj: bool):
    _, mid, _ = st.columns([1, 6, 1])
    with mid:
        st.markdown("## Quantitative Model")
        st.caption("Every number the app shows comes from the steps below, in this order. Values "
                   "marked **live** use your current sidebar settings and payout tables.")

        st.markdown("""
| Step | What happens | Output |
|---|---|---|
| 1 | Project minutes from recent games | expected minutes $\\hat m$ |
| 2 | Rescale past games to $\\hat m$, recency-weight them | mean $\\mu$ and spread $\\sigma$ |
| 3 | Adjust for injured teammates (two channels) | shifted $\\mu$, $\\sigma$, $\\hat m$ |
| 4 | Pull $\\mu$ toward the PrizePicks line | anchored $\\mu$ |
| 5 | Turn $\\mu,\\sigma$ into a probability (normal or negative binomial) | $P(\\text{more})$ |
| 6 | Shrink toward 50% | model probability |
| 7 | Blend with vig-free sportsbook odds (if loaded) | **Prob** on each leg |
| 8 | Combine legs into entries with the payout table | **Model EV**, chance paid |
""")

        # ------------------------------------------------------------ 1-2 projection
        st.divider()
        _h("1 · Minutes", "Minutes drive almost everything, and they change fastest, so they get "
           "their own, shorter memory.")
        st.markdown(
            f"Game $i$ is the $i$-th most recent game ($i=0$ is the last one). Each game gets a "
            f"decay weight that halves every $h$ games. Last season's games are multiplied by "
            f"$\\lambda$ = **{s.prev_season_weight:g}** (live), because roles change over the summer.")
        st.latex(r"d_i(h) = 0.5^{\,i/h} \qquad s_i = \begin{cases}1 & \text{this season}\\ \lambda & \text{last season}\end{cases}")
        st.latex(r"\hat m = \frac{\sum_i d_i(h_m)\, s_i\, \mathrm{MIN}_i}{\sum_i d_i(h_m)\, s_i}")
        st.markdown(f"Minutes half-life $h_m$ = **{s.minutes_half_life:g} games** (live). "
                    f"The last {s.max_games} games are used at most; players with fewer than "
                    f"**{s.min_games}** games are skipped.")

        _h("2 · Production: mean and spread")
        st.markdown(
            "Each past game's stat $x_i$ is rescaled to tonight's expected minutes, so a "
            "24-minute blowout doesn't drag down a 34-minute player. The ratio is capped so "
            "one odd game can't explode. Games under 8 minutes are ignored.")
        st.latex(r"\tilde x_i = x_i \cdot \operatorname{clip}\!\left(\frac{\hat m}{\mathrm{MIN}_i},\ 0.6,\ 1.6\right)")
        st.markdown(f"Production uses the longer half-life $h$ = **{s.half_life:g} games** (live), "
                    "with weights $w_i = d_i(h)\\,s_i$:")
        st.latex(r"\mu = \frac{\sum w_i \tilde x_i}{\sum w_i} \qquad "
                 r"v = \frac{\sum w_i (\tilde x_i-\mu)^2}{\sum w_i}")
        st.markdown("Weighted samples behave like fewer games than they contain. The effective "
                    "sample size corrects the variance, and an extra term adds the uncertainty "
                    "in the mean itself (we don't know $\\mu$ exactly either):")
        st.latex(r"n_{\text{eff}} = \frac{(\sum w_i)^2}{\sum w_i^2} \qquad "
                 r"\sigma^2 = v\cdot\frac{n_{\text{eff}}}{n_{\text{eff}}-1}\cdot\left(1+\frac{1}{n_{\text{eff}}}\right)")
        st.caption("Combo stats (PRA, Pts+Rebs, Fantasy Score...) are summed per game first, then "
                   "projected as one number, so their natural correlation is built in.")

        # ------------------------------------------------------------ 3 injuries
        st.divider()
        _h("3 · Injured teammates", "Live: " + ("on" if use_inj_adj else "off (Adjust for injured "
           "teammates is turned off in Model settings)"))
        st.markdown(
            "When teammate $X$ is out, his minutes and his shots have to go somewhere. Two "
            "channels handle that, fit on 577 games last season where exactly one rotation "
            "player sat. Team numbers use the team's last 10 games, and a game a player missed "
            "counts as 0.")

        st.markdown("**Role similarity** is a measured version of position. From per-36 stats "
                    "over both seasons, as z-scores against the league:")
        st.latex(r"\text{big}_j = z(\mathrm{REB}) + 0.5\,z(\mathrm{BLK}) - 0.3\,z(\mathrm{3PA}) "
                 r"\qquad \text{hand}_j = z(\mathrm{AST})")
        st.latex(rf"\text{{sim}}_j = e^{{-d_j/{adjust.ROLE_TAU:g}}}, \quad "
                 r"d_j = \sqrt{(\text{big}_j-\text{big}_X)^2 + (\text{hand}_j-\text{hand}_X)^2}")
        st.caption("Listed position nudges it: anyone listed C counts as a big (big ≥ 0.8); a pure "
                   "guard is capped at big ≤ −0.3.")

        st.markdown("**Channel 1, minutes.** Who plays $X$'s minutes: similar players with room to "
                    "play more. Every stat then moves at that player's own per-minute rate.")
        st.latex(r"w_j = \text{sim}_j \cdot \operatorname{clip}(36-\mathrm{MIN}_j,1,36) \qquad "
                 r"\Delta\mathrm{MIN}_j = \mathrm{MIN}_X\,\frac{w_j}{\sum_k w_k}")
        st.latex(r"\Delta \text{stat}_j^{(1)} = \Delta\mathrm{MIN}_j \cdot \frac{\text{stat}_j}{\mathrm{MIN}_j}")
        st.caption(f"Minutes are capped at {adjust.MAX_MINUTES:g}. Rebounds, blocks and steals move "
                   "through this channel only.")

        st.markdown("**Channel 2, usage.** The replacement minutes only cover part of $X$'s shots. "
                    "The rest go to the players who already shoot most, whatever their position "
                    "(the Curry → Podziemski/Lendeborg case), tilted a bit by role:")
        st.latex(r"E = \mathrm{FGA}_X - \sum_k \Delta\mathrm{MIN}_k\,\frac{\mathrm{FGA}_k}{\mathrm{MIN}_k}")
        st.latex(rf"u_j = (\mathrm{{FGA}}_j + 0.3)^{{{adjust.USAGE_POW_FGA:g}}}\cdot \text{{sim}}_j \qquad "
                 r"\Delta\mathrm{FGA}_j = E\,\frac{u_j}{\sum_k u_k}")
        st.latex(rf"\Delta\mathrm{{PTS}}_j^{{(2)}} = \Delta\mathrm{{FGA}}_j \cdot \frac{{\mathrm{{PTS}}_j}}{{\mathrm{{FGA}}_j}} \cdot {adjust.EXTRA_SHOT_EFF:g}")
        st.markdown(
            f"- The **{adjust.EXTRA_SHOT_EFF:g}** is the usage-efficiency cost: extra shots go in "
            "less often than a player's usual ones.\n"
            f"- 3PA spread with power {adjust.USAGE_POW_3PA:g} and FTA with power "
            f"{adjust.USAGE_POW_FTA:g}; only {adjust.KAPPA_3PA_FTA:.0%} of the missing ones are re-taken.\n"
            f"- Assists go to ball handlers: $(\\mathrm{{AST}}_j+0.3)^{{{adjust.USAGE_POW_AST:g}}}$, no role term.\n"
            "- Makes and turnovers follow the extra shots at the player's own rates.")

        st.markdown("**Then three corrections:**")
        st.latex(r"\Delta = \Big[(1-\alpha)\,\Delta^{\text{channels}} + \alpha\,\Delta^{\text{with/without}}\Big]"
                 r"\cdot \varphi \cdot c, \qquad \alpha=\frac{n}{n+10}")
        st.markdown(
            "- **History** ($\\alpha$): blend in this season's real with/without split, where $n$ is "
            f"games $j$ played without $X$. Only for teammates who play {adjust.HISTORY_MIN_MINUTES}+ "
            "minutes. With 10 games apart, it's half the answer.\n"
            "- **No double counting** ($\\varphi$): the share of $j$'s weighted baseline games in "
            "which $X$ actually played (same team only). If $X$ has already missed the last "
            "5 games, those games already show $j$'s bigger role.\n"
            f"- **Calibration** ($c$): the raw estimate overshot by about 2.5× in the backtest. "
            f"Changes under {adjust.RAMP_START:.0%} of the projection are ignored, phased in "
            f"until {adjust.RAMP_FULL:.0%}, and **{adjust.KEEP:.0%}** is kept.")
        st.markdown("The spread grows with the mean, as it does for counts:")
        st.latex(r"\mu' = \mu + \Delta \qquad \sigma' = \sigma\cdot\operatorname{clip}\!\left(\sqrt{\mu'/\mu},\ 0.8,\ 1.3\right)")
        st.caption("Backtest on this season (projections built only from earlier games): ties the "
                   "previous version overall; better for top scorers' shots when a star sits "
                   "(error 3.28 → 3.16) and bigs' rebounds when a big sits (2.72 → 2.66). "
                   "Players listed OUT are skipped; GTD players are flagged, not adjusted.")

        # ------------------------------------------------------------ 4-6 probability
        st.divider()
        _h("4 · Anchor to the line")
        st.markdown(
            f"PrizePicks already knows things the stats don't (news, sharp money). A big gap "
            f"between model and line is more often a model miss than an edge, so the mean is "
            f"pulled toward the line $L$ with $a$ = **{s.line_weight:g}** (live):")
        st.latex(r"\mu_a = (1-a)\,\mu + a\,L")

        _h("5 · From a projection to a probability")
        st.markdown("**Normal** for most stats. A whole-number line like 22 can push, so the "
                    "continuity correction treats exactly 22 as the band 21.5–22.5:")
        st.latex(r"P(\text{more}) = 1-\Phi\!\left(\frac{L-\mu_a}{\sigma}\right) \quad (L = 22.5) "
                 r"\qquad P(\text{push}) = \Phi\!\left(\tfrac{L+0.5-\mu_a}{\sigma}\right) - \Phi\!\left(\tfrac{L-0.5-\mu_a}{\sigma}\right) \quad (L=22)")
        st.markdown("**Negative binomial** for low, lumpy counts (threes, blocks, steals, "
                    "turnovers, free throws made, offensive rebounds, fouls). It's matched to the "
                    "same mean and variance, and falls back to Poisson when the variance is "
                    "no bigger than the mean:")
        st.latex(r"r = \frac{\mu_a^2}{\sigma^2-\mu_a}, \quad p = \frac{\mu_a}{\sigma^2} "
                 r"\qquad P(\text{more}) = 1 - F_{\text{NB}}(\lfloor L \rfloor)")
        st.markdown("Pushes are taken out (PrizePicks refunds the leg), so the side's probability is "
                    "$P(\\text{more}) / (P(\\text{more}) + P(\\text{less}))$.")

        _h("6 · Shrink toward 50%")
        st.markdown(f"Simple models are overconfident, so every probability is pulled toward a "
                    f"coin flip by $k$ = **{s.shrink:g}** (live). The higher side is the pick.")
        st.latex(r"p_{\text{model}} = 0.5 + (P - 0.5)(1-k)")

        # ------------------------------------------------------------ 7 books
        st.divider()
        _h("7 · Sportsbook odds (optional)")
        st.markdown("Each book's American odds become probabilities, and the book's margin (the "
                    "vig) is removed by normalising the two sides:")
        st.latex(r"q(\text{odds}) = \begin{cases} \dfrac{100}{\text{odds}+100} & \text{odds}>0 \\[6pt] "
                 r"\dfrac{-\text{odds}}{-\text{odds}+100} & \text{odds}<0\end{cases} "
                 r"\qquad p_{\text{over}}^{\text{fair}} = \frac{q_{\text{over}}}{q_{\text{over}}+q_{\text{under}}}")
        st.markdown(
            "Books often hang a different number (say 23.5 when PrizePicks has 22.5). For each "
            "quote, the app solves for the **mean that makes the book's price fair**, using this "
            "player's own distribution shape, then takes the median across books ($\\mu_{\\text{book}}$) and reads off the probability at the PrizePicks line:")
        st.latex(r"\text{find } m:\ P_m(X > L_{\text{book}}) = p_{\text{over}}^{\text{fair}} \quad\Rightarrow\quad "
                 r"p_{\text{book}} = P_{\mu_{\text{book}}}(X > L_{\text{PP}})")
        st.markdown(f"Then the two are blended with $b$ = **{s.book_weight:g}** (live). Without "
                    "odds, $p_{\\text{model}}$ is used alone.")
        st.latex(r"\textbf{Prob} = b\,p_{\text{book}} + (1-b)\,p_{\text{model}}")

        # ------------------------------------------------------------ 8 entries
        st.divider()
        _h("8 · Entries: chance paid and Model EV")
        st.markdown("Legs are treated as independent. The chance of exactly $k$ hits out of $n$ "
                    "legs (each with its own $p_i$) is built up one leg at a time:")
        st.latex(r"P_0 = [1], \qquad P^{(i)}_k = P^{(i-1)}_k (1-p_i) + P^{(i-1)}_{k-1}\, p_i")
        st.markdown("With a payout table $M_k$ (multiple of the stake for $k$ hits):")
        st.latex(r"\textbf{Model EV} = \sum_k P_k\, M_k - 1 \qquad "
                 r"\text{chance paid} = \sum_{k:\,M_k>0} P_k")
        st.markdown("The **break-even** per-leg probability $p^*$ solves $\\text{EV}=0$ with all legs "
                    "equal. For Power it's simply $p^* = (1/M_n)^{1/n}$. Live, from your payout tables:")
        rows = []
        for kind, table in (("Power", power), ("Flex", flex)):
            for n, pay in sorted(table.items()):
                rows.append({"Entry": f"{n}-pick {kind}", "Payout": lu_mod.payout_label(pay),
                             "Break-even per leg": f"{lu_mod.breakeven_prob(pay, n):.1%}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown(
            "**Lineup builder.** Keeps each player's best leg, takes the top of the pool, and "
            "repeatedly picks the highest-EV combination that: uses at least two teams; has no "
            "more than *Max legs per game* from one game (same-game legs are correlated, which "
            "the independence formula ignores); differs from every earlier lineup by *Min "
            "different legs between lineups*; and doesn't use a player more than *Max lineups per player* times. "
            "Only lineups with EV ≥ 0 are kept.")

        # ------------------------------------------------------------ 9 tracking
        st.divider()
        _h("9 · Scoring the model")
        st.markdown(
            "- **Tracker profit** per lineup: $\\text{stake}\\cdot M_{\\text{hits}} - \\text{stake}$. "
            "Lineups with a push or DNP are flagged instead of guessed, because PrizePicks "
            "re-prices them.\n"
            "- **Calibration:** legs are grouped by predicted probability (<55%, 55–58%, …, 65%+); "
            "for each group, the average predicted vs. the share that actually hit. A good model "
            "has these close. EV numbers are only as good as this table.\n"
            "- **History accuracy:** of the saved legs rated at or above the slider, the share "
            "that were right (pushes and DNPs excluded).")

        # ------------------------------------------------------------ worked example
        st.divider()
        _h("Worked example (live)", "A made-up player, run through steps 4–8 with your settings.")
        mu, sd, line = 24.3, 6.8, 22.5
        p = model.Projection(mean=mu, sd=sd, minutes=33.0, games=20, count_model=False)
        anch = model.anchored(p, line, s.line_weight)
        p_over, p_under, _ = model.probabilities(anch, line)
        raw = p_over / (p_over + p_under)
        pm = model.shrink(raw, s.shrink)
        p_book = 0.52
        blended = s.book_weight * p_book + (1 - s.book_weight) * pm
        four = [blended, 0.58, 0.57, 0.56]
        ev4, paid4 = lu_mod.entry_ev(four, power.get(4, {4: 10.0}))
        st.markdown(f"""
| Step | Calculation | Result |
|---|---|---|
| Projection | from steps 1–3 | $\\mu$ = {mu}, $\\sigma$ = {sd} |
| Anchor | $(1-{s.line_weight:g})\\cdot{mu} + {s.line_weight:g}\\cdot{line}$ | $\\mu_a$ = {anch.mean:.2f} |
| Normal | $1-\\Phi(({line}-{anch.mean:.2f})/{sd})$ | {raw:.1%} more |
| Shrink | $0.5 + ({raw:.3f}-0.5)(1-{s.shrink:g})$ | {pm:.1%} |
| Books | say books' fair price at {line} is {p_book:.0%} over | {s.book_weight:g}·{p_book:.2f} + {1 - s.book_weight:g}·{pm:.3f} = **{blended:.1%}** |
| 4-pick Power | with three more legs at 58%, 57%, 56% | chance paid {paid4:.1%}, Model EV **{ev4 - 1:+.1%}** |
""")
        st.caption("Notice how much each step softens the edge: a projection 1.8 above the line "
                   "ends up only a few points above 50%. That's deliberate: it keeps EV numbers "
                   "honest about how little a simple stats model can know that the line doesn't.")

        st.divider()
        _h("Known limits")
        st.markdown(
            "- **Independence.** EV assumes legs don't move together. Same-game legs do (a "
            "blowout lowers everyone's minutes), which is why the builder limits them.\n"
            "- **No matchup or pace adjustment** yet. Opponent defense and game total aren't in "
            "the projection; sportsbook odds are the main way that information gets in.\n"
            "- **Line moves.** The model rates the line it was given. If PrizePicks moves the line "
            "later, re-fetch the board.\n"
            "- **Payout variations.** Goblins, demons and some states pay differently from the "
            "table; the EV is only right for the payouts in Settings.")
