"""The "Quantitative Model" tab: the whole calculation, step by step.

Numbers marked "live" are computed from the current Settings tab and payout
tables, so this page always matches what the app is actually doing.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from testudo import config
from testudo.engine import adjust, lineups as lu_mod, matchup, model


def _h(title: str, sub: str = ""):
    st.markdown(f"### {title}")
    if sub:
        st.caption(sub)


def render(s: model.Settings, power: dict, flex: dict, use_inj_adj: bool,
           use_game_adj: bool = True):
    _, mid, _ = st.columns([1, 6, 1])
    with mid:
        st.markdown("## Quantitative Model")
        st.caption("Every number the app shows comes from the steps below, in this order. Values "
                   "marked **live** use your current Settings tab values and payout tables.")

        st.markdown("""
| Step | What happens | Output |
|---|---|---|
| 1 | Project minutes from recent games | expected minutes $\\hat m$ |
| 2 | Rescale past games to $\\hat m$, recency-weight them | mean $\\mu$ and spread $\\sigma$ |
| 3 | Adjust for injured teammates (two channels) | shifted $\\mu$, $\\sigma$, $\\hat m$ |
| 4 | Scale for tonight's pace, opponent and blowout risk | scaled $\\mu$, $\\sigma$ |
| 5 | Pull $\\mu$ toward the average that makes the line a 50/50 | anchored $\\mu$ |
| 6 | Turn $\\mu,\\sigma$ into a probability (normal or negative binomial) | $P(\\text{more})$ |
| 7 | Shrink toward 50% | model probability |
| 8 | Blend with vig-free sportsbook odds (if loaded) | **Prob** on each leg |
| 9 | Combine legs into entries with the payout table | **Model EV**, chance paid |
""")
        st.caption("Tuned on Nov 14 against two seasons of box scores (about 24,500 player-games, "
                   "every projection made only from earlier games) and checked on the first two "
                   "days of real PrizePicks lines. What changed and why is in **How it was tuned** "
                   "near the bottom.")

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
        st.markdown(f"Minutes half-life $h_m$ = **{s.minutes_half_life:g} games** (live; the "
                    f"default went from 5 to {config.MINUTES_HALF_LIFE} because the shorter memory "
                    f"predicted minutes better in both seasons). "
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
        st.latex(r"\mu = \frac{\sum w_i \tilde x_i}{\sum w_i}")
        st.markdown(
            "**Spread: how erratic the player is.** For bell-curve stats the spread is measured "
            "from the games *as they were actually played* ($x_i$, not the rescaled "
            "$\\tilde x_i$), because a player's minutes swing from night to night and that swing "
            "is part of how erratic his results are. Rescaling every game to the same minutes "
            "hid it. Count stats (threes, steals, ...) keep the rescaled games.")
        st.latex(r"\bar x = \frac{\sum w_i x_i}{\sum w_i} \qquad v = \frac{\sum w_i (x_i-\bar x)^2}{\sum w_i}")
        st.markdown("Weighted samples behave like fewer games than they contain. The effective "
                    "sample size corrects the variance, an extra term adds the uncertainty in "
                    "the mean itself, and a final factor $c$ = "
                    f"**{config.SPREAD_INFLATION:g}** comes from the backtest:")
        st.latex(r"n_{\text{eff}} = \frac{(\sum w_i)^2}{\sum w_i^2} \qquad "
                 r"\sigma^2 = c^2\cdot v\cdot\frac{n_{\text{eff}}}{n_{\text{eff}}-1}\cdot\left(1+\frac{1}{n_{\text{eff}}}\right)")
        st.caption("Why: with the old spread, results landed within one σ of the projection only "
                   "53–66% of the time (a bell curve expects 68%), so real results varied 25–50% "
                   "more than the model thought and it was too sure of itself. With this spread "
                   "it's 69–74% in both seasons.")
        st.caption("Combo stats (PRA, Pts+Rebs, Fantasy Score...) are summed per game first, then "
                   "projected as one number, so their natural correlation is built in.")

        # ------------------------------------------------------------ 3 injuries
        st.divider()
        _h("3 · Injured teammates", "Live: " + ("on" if use_inj_adj else "off (Injury Burden "
           "is turned off on the Settings tab)"))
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

        st.markdown("**Then four corrections:**")
        st.latex(r"\Delta = \Big[(1-\alpha)\,\Delta^{\text{channels}} + \alpha\,\Delta^{\text{with/without}}\Big]"
                 r"\cdot g \cdot \varphi \cdot c, \qquad \alpha=\frac{n}{n+10}")
        st.markdown(
            "- **History** ($\\alpha$): blend in this season's real with/without split, where $n$ is "
            f"games $j$ played without $X$. Only for teammates who play {adjust.HISTORY_MIN_MINUTES}+ "
            "minutes. With 10 games apart, it's half the answer.\n"
            "- **No double counting** ($\\varphi$): the share of $j$'s weighted baseline games in "
            "which $X$ actually played (same team only). If $X$ has already missed the last "
            "5 games, those games already show $j$'s bigger role.\n"
            "- **Stat type** ($g$): scoring is what really moves when teammates sit. The "
            f"rebound, block and steal parts are kept at **{adjust.COMPONENT_KEEP['REB']:g}** and the "
            f"assist part at **{adjust.COMPONENT_KEEP['AST']:g}** of the estimate; for a combo "
            "stat, $g$ is the average over its parts, weighted by how much each part moves.\n"
            "- **Calibration** ($c$): how much is kept depends on how many **shots the team is "
            "missing**, $F$ = the out rotation players' recent field-goal attempts per game, "
            f"added up. Changes under {adjust.RAMP_START:.0%} of the projection are also "
            f"ignored (phased in until {adjust.RAMP_FULL:.0%}).")
        st.latex(rf"c = {adjust.KEEP:g}\cdot\operatorname{{clip}}\!\left(\frac{{F-{adjust.MISSING_START:g}}}"
                 rf"{{{adjust.MISSING_FULL:g}-{adjust.MISSING_START:g}}},\,0,\,1\right)")
        st.markdown(
            f"So a low-usage role player sitting ({adjust.MISSING_START:g} shots or fewer) changes "
            f"nothing, one star (about 18–20 shots) applies roughly a third of the full "
            f"**{adjust.KEEP:.0%}**, and a team missing {adjust.MISSING_FULL:g}+ shots gets all of "
            "it. In the backtest the raw estimate carried no signal below 10 missing shots and "
            "was right about 40–50% of the way above 30, in both seasons; missing shots "
            "predicted this better than missing minutes did.")
        st.markdown("The spread grows with the mean, as it does for counts:")
        st.latex(r"\mu' = \mu + \Delta \qquad \sigma' = \sigma\cdot\operatorname{clip}\!\left(\sqrt{\mu'/\mu},\ 0.8,\ 1.3\right)")
        st.caption("Backtest, average miss on the affected player-games (no adjustment → previous "
                   "version → this one): 2025-26: 3.615 → 3.599 → 3.589; 2026-27: 3.490 → 3.465 → "
                   "3.454. Points and combos gain most; rebounds are about even with no "
                   "adjustment. Players listed OUT are skipped; day-to-day players are flagged "
                   "but still counted as playing, so check the news when a backup's line looks "
                   "like a starter's.")

        # ------------------------------------------------------------ 4 game context
        st.divider()
        _h("4 · Tonight's game: pace, matchup, blowout risk",
           "Live: " + ("on" if use_game_adj else "off (Pace & matchup is turned off on the "
                       "Settings tab)") + ". Needs the opponent, so it applies to fetched boards.")
        st.markdown(
            "Three small multipliers, all measured from box scores. Every team number below is a "
            "recency-weighted average of that team's games (half-life "
            f"{matchup.HALF_LIFE:g} games, last season at {matchup.PREV_SEASON:g}) mixed with "
            f"$K$ = {matchup.K_GAMES:g} games of \"league average\", so a few odd games can't "
            "create a fake strength or weakness:")
        st.latex(r"T = \frac{\sum_g w_g\, v_g + K\cdot \text{league}}{\sum_g w_g + K}")
        st.markdown("**Pace.** Possessions are estimated per team and game, and a game's pace is "
                    "the two teams' average per 48 minutes. Tonight's expected pace is compared "
                    "with the pace of the games the player's projection was built from (same "
                    "weights $w_i$):")
        st.latex(r"\text{poss} = \mathrm{FGA} - \mathrm{OREB} + \mathrm{TOV} + 0.44\,\mathrm{FTA} "
                 r"\qquad \text{pace}_{\text{exp}} = T^{\text{pace}}_{\text{team}} + T^{\text{pace}}_{\text{opp}} - \text{league}")
        st.latex(rf"d_{{\text{{pace}}}} = {matchup.PACE_BETA:g}\cdot\left(\frac{{\text{{pace}}_{{\text{{exp}}}}}}"
                 r"{\sum w_i\,\text{pace}_i / \sum w_i} - 1\right)")
        st.markdown("**Matchup.** For each defense and position group (G / F / C), what it "
                    "allowed per possession in each box-score column $c$, relative to the league "
                    "($A_c$, where 1 = average). A stat's matchup effect weights its columns by "
                    "how much of the player's stat comes from each ($\\bar x_c$ is his weighted "
                    "average, $k_c$ the stat's weight on that column):")
        st.latex(rf"d_{{\text{{match}}}} = {matchup.MATCHUP_BETA:g}\cdot"
                 r"\frac{\sum_c k_c\,\bar x_c\,(A_c - 1)}{\sum_c k_c\,\bar x_c}")
        st.markdown(f"Only **{matchup.MATCHUP_BETA:.0%}** of the measured matchup is applied: that's "
                    "how much of it carried over to later games.")
        st.markdown(f"**Blowout risk.** For players projected at {matchup.STARTER_MINUTES:g}+ "
                    "minutes, a lopsided game means sitting early. The mismatch is the gap in the "
                    "two teams' point differentials ($T^{\\text{net}}$):")
        st.latex(rf"d_{{\text{{blow}}}} = -{matchup.BLOWOUT_BETA:g}\cdot"
                 r"\frac{|T^{\text{net}}_{\text{team}} - T^{\text{net}}_{\text{opp}}|}{10}")
        st.latex(rf"\mu' = \mu\,(1+d), \quad \sigma' = \sigma\,(1+d), \qquad "
                 rf"d = \operatorname{{clip}}(d_{{\text{{pace}}}}+d_{{\text{{match}}}}+d_{{\text{{blow}}}},\ "
                 rf"-{matchup.MAX_SHIFT:g},\ {matchup.MAX_SHIFT:g})")
        st.caption("Honest size of this: fit on the first half of 2025-26, it cut the average miss "
                   "by 0.2–0.5% on the second half and 0.1–0.3% this season. Real, but small: "
                   "most shifts are under 3%. Extra minutes for bench players in blowouts were "
                   "tested too and made things worse, so they're not included. The Lines & legs "
                   "table shows each leg's shift in the **Game adj** column.")

        # ------------------------------------------------------------ 4-6 probability
        st.divider()
        _h("5 · Anchor to the line")
        st.markdown(
            f"PrizePicks already knows things the stats don't (news, sharp money). A big gap "
            f"between model and line is more often a model miss than an edge, so the mean is "
            f"pulled toward the line with $a$ = **{s.line_weight:g}** (live).")
        st.markdown(
            "The target is not the line itself. A line is a 50/50 point, not an average, and "
            "for lopsided stats the average that makes a line a coin flip sits a little above "
            "it. Pulling toward the raw line would treat the line as an average and tilt every "
            "pick toward Less, so the target is $\\mu_L$, the average at which this player's "
            "own curve (step 6) gives exactly 50% at $L$:")
        st.latex(r"\mu_a = (1-a)\,\mu + a\,\mu_L \qquad P(\text{more}\mid\mu_L) = 50\%")
        st.markdown(
            "For the normal curve that is $\\mu_L = L + s\\,\\sigma$ (the shift $s$ below); for "
            "counts it is solved numerically. Goblin and demon lines are set off the 50/50 "
            "point on purpose, so they're pulled toward the same player's **standard** line "
            "instead, then priced at their own line.")

        _h("6 · From a projection to a probability")
        st.markdown("**Normal** for most stats, with one correction. Results are lopsided: a few "
                    "big games pull a player's average above his typical game, so he beats his "
                    "own average less than half the time (46–49% in the backtest). The curve is "
                    f"shifted toward \"less\" by $\\kappa$ = **{config.SKEW_SHIFT:g}** times how "
                    "spread out the player is relative to his average:")
        st.latex(r"z = \frac{L-\mu_a}{\sigma} + \kappa\cdot\min\!\left(\frac{\sigma}{\mu_a},\,1.5\right) "
                 r"\qquad P(\text{more}) = 1-\Phi(z)")
        st.markdown("A whole-number line like 22 can push, so exactly 22 is treated as the band "
                    "21.5–22.5 (the same shift applies to both edges):")
        st.latex(r"P(\text{push}) = \Phi\!\left(\tfrac{L+0.5-\mu_a}{\sigma}+s\right) - \Phi\!\left(\tfrac{L-0.5-\mu_a}{\sigma}+s\right), "
                 r"\quad s = \kappa\cdot\min(\sigma/\mu_a,\,1.5)")
        st.markdown("**Negative binomial** for low, lumpy counts (threes, blocks, steals, "
                    "turnovers, free throws made, offensive rebounds, fouls). It's matched to the "
                    "mean, but only "
                    f"**{config.COUNT_OVERDISPERSION:.0%}** of the measured spread beyond a plain "
                    "Poisson count is kept ($v$); it falls back to Poisson when there's none:")
        st.latex(rf"v = \mu_a + {config.COUNT_OVERDISPERSION:g}\,(\sigma^2-\mu_a) \qquad "
                 r"r = \frac{\mu_a^2}{v-\mu_a}, \quad p = \frac{\mu_a}{v} "
                 r"\qquad P(\text{more}) = 1 - F_{\text{NB}}(\lfloor L \rfloor)")
        st.caption("Why half: the full measured spread made zero-games look too likely, which "
                   "overrated \"less than 0.5\" picks. On steals it said a player gets at least one "
                   "50.3% of the time; the real figure is 51.4%, and with half it says 51.3%.")
        st.markdown("Pushes are taken out (PrizePicks refunds the leg), so the side's probability is "
                    "$P(\\text{more}) / (P(\\text{more}) + P(\\text{less}))$.")

        _h("7 · Shrink toward 50%")
        st.markdown(f"Simple models are overconfident, so every probability is pulled toward a "
                    f"coin flip by $k$ = **{s.shrink:g}** (live). The higher side is the pick.")
        st.latex(r"p_{\text{model}} = 0.5 + (P - 0.5)(1-k)")

        # ------------------------------------------------------------ 7 books
        st.divider()
        _h("8 · Sportsbook odds (optional)")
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
        _h("9 · Entries: chance paid and Model EV")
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
        _h("10 · Scoring the model")
        st.markdown(
            "- **Tracker profit** per lineup: $\\text{stake}\\cdot M_{\\text{hits}} - \\text{stake}$. "
            "Pushed legs and players who didn't play are removed and the entry is paid at the "
            "smaller size, as PrizePicks does; with fewer than 2 legs left the stake is "
            "refunded.\n"
            "- **Calibration:** legs are grouped by predicted probability (<55%, 55–58%, …, 65%+); "
            "for each group, the average predicted vs. the share that actually hit. A good model "
            "has these close. EV numbers are only as good as this table.\n"
            "- **History accuracy:** of the saved legs rated inside the slider's range, the share "
            "that were right (pushes and DNPs excluded). Each game's legs are graded as soon as "
            "it's final.")

        # ------------------------------------------------------------ tuning
        st.divider()
        _h("How it was tuned (Nov 14)",
           "Two tests. The backtest is the strong one; the real lines are only two days.")
        st.markdown(
            "**Backtest on box scores.** Every player-game of 2025-26 and 2026-27 was projected "
            "from earlier games only, about 24,500 projections per stat. Changes were fit on "
            "2025-26 and kept only if they also helped on 2026-27.")
        st.markdown("""
| Change | Evidence | Kept? |
|---|---|---|
| Spread from games as played, × 1.08 | Results within one σ: 53–66% before, 69–74% after (target 68%), both seasons | Yes |
| Minutes half-life 5 → 3 | PRA average miss 6.19 → 6.17 (2025-26) and 6.29 → 6.27 (2026-27) | Yes |
| Skew shift 0.10 | Players beat their own projection 46–49% of the time, not 50% | Yes |
| Count stats: half the extra spread | Best fit for threes, steals, turnovers and blocks in both seasons | Yes |
| Pace, matchup, blowout | Average miss down 0.1–0.5% on later games | Yes, small |
| Injury scaling by missing shots | Beat the previous version in every stat, both seasons | Yes |
| Recency half-life (8, 16, 24 vs 12) | Within noise of 12 on 2025-26 | No change |
| Last-season weight (0 to 0.25) | 0.25 had the lowest miss | No change |
| Extra bench minutes in blowouts | Made later games worse | Left out |
""")
        st.markdown(
            "**Real PrizePicks lines.** The 1,066 decided standard legs saved in History on "
            "Nov 13–14 were re-rated using only stats from before each day.")
        st.markdown("""
| | Old model (as saved) | This version |
|---|---|---|
| Legs rated 55%+ | 330 | 96 |
| Share of those that hit | 47.6% | 46.9% |
| What the model expected for them | 58.6% | 57.1% |
| Highest rating given | 80.7% | 62.6% |
| Log loss (coin flip = 0.6931, lower is better) | 0.7067 | 0.6960 |
""")
        st.markdown(
            "What that says, plainly: the new version is far less overconfident and flags a "
            "third as many legs, but **neither version has shown an edge over the lines yet**. "
            "Picks rated 55%+ hit under 50% on both days, and on these two days the "
            "probabilities would have scored better the closer they were to 50%. That's why "
            f"trust in the line went from 0.5 to **{config.LINE_WEIGHT:g}** and shrink from 0.2 "
            f"to **{config.SHRINK:g}**. Two days (eight games, with legs from the same game "
            "moving together) can't settle how far to go; a few thousand graded legs can. "
            "Until then, read **Prob** as a ranking and Model EV as optimistic.")

        # ------------------------------------------------------------ worked example
        st.divider()
        _h("Worked example (live)", "A made-up player, run through steps 5–9 with your settings.")
        mu, sd, line = 24.3, 6.8, 22.5
        p = model.Projection(mean=mu, sd=sd, minutes=33.0, games=20, count_model=False)
        anch = model.anchored(p, line, s.line_weight)
        fair = model.fair_mean(p, line)
        p_over, p_under, _ = model.probabilities(anch, line)
        raw = p_over / (p_over + p_under)
        skew_ = config.SKEW_SHIFT * min(sd / anch.mean, 1.5)
        pm = model.shrink(raw, s.shrink)
        p_book = 0.52
        blended = s.book_weight * p_book + (1 - s.book_weight) * pm
        four = [blended, 0.58, 0.57, 0.56]
        ev4, paid4 = lu_mod.entry_ev(four, power.get(4, {4: 10.0}))
        st.markdown(f"""
| Step | Calculation | Result |
|---|---|---|
| Projection | from steps 1–4 | $\\mu$ = {mu}, $\\sigma$ = {sd} |
| Anchor | $(1-{s.line_weight:g})\\cdot{mu} + {s.line_weight:g}\\cdot{fair:.2f}$ (50/50 average at {line}) | $\\mu_a$ = {anch.mean:.2f} |
| Normal | $1-\\Phi(({line}-{anch.mean:.2f})/{sd} + {skew_:.3f})$ | {raw:.1%} more |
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
            "- **Day-to-day players count as playing.** Only players listed OUT move teammates' "
            "projections. When a backup's line is far above his projection, the line usually "
            "knows about a role change.\n"
            "- **Pace and matchup are small and need the opponent.** Pasted lines without an "
            "opponent skip them. Home court and sportsbook spreads aren't used.\n"
            "- **Line moves.** The model rates the line it was given. If PrizePicks moves the line "
            "later, re-fetch the board.\n"
            "- **Payout variations.** Goblins, demons and some states pay differently from the "
            "table; the EV is only right for the payouts in Settings.")
