# Testudo

Testudo is a personal tool that estimates the chance each PrizePicks NBA line goes **more** or **less**, then builds a set of diversified lineups and shows each one's expected return. It also tracks your saved lineups so you can see whether the probabilities hold up.

> Probabilities are model estimates, not guarantees. Even good lineups lose most of the time. Check that PrizePicks is legal where you live, and only play with money you can afford to lose.

## Setup (Windows, once)

1. Install **Python 3.11 or newer** from python.org. On the first installer screen, tick **"Add python.exe to PATH"**.
2. Double-click **`run.bat`** in this folder. The first run creates a virtual environment and installs the packages (a minute or two), then opens the app in your browser.

After that, `run.bat` just starts the app. To run it from a VS Code terminal instead:

```
.venv\Scripts\activate
streamlit run app.py
```

## Sportsbook odds (recommended)

Testudo can blend in sportsbook prices (FanDuel, DraftKings, BetMGM, Caesars and others) from The Odds API. This is the most useful input the app has: when PrizePicks' line is stale compared to where the books have moved, that gap is the most reliable kind of edge.

1. Get a free key at the-odds-api.com (500 credits a month; the $30 plan has 20,000).
2. On **Lines & legs**, open **Load tonight's lines**, click **Add API key** next to Sportsbook odds, paste it and click **Save key**. It's stored in `data/odds_api_key.txt`, which is excluded from GitHub.
3. After loading PrizePicks lines, pick which stats to price and click **Fetch sportsbook odds**. Each stat costs about 1 credit per game, so 10 games × 5 stats ≈ 50 credits.

How it's used: each book's over/under prices are converted to fair probabilities (the book's margin removed). If a book's line differs from PrizePicks' (for example 26.5 vs. 24.5), the app works out the projection that book's price implies and reads off the probability at the PrizePicks line. The books' consensus is blended with the model: 70% books / 30% model by default (**Trust in sportsbooks** in the the Settings tab).

Books don't offer every PrizePicks stat. FG attempted, 3-PT attempted and Fantasy Score usually have no sportsbook line, so those legs stay model-only. With **Require sportsbook odds** ticked, they aren't auto-selected.

## Injuries

Testudo reads ESPN's public injury report automatically (once per session, and again with **Update injury report** in the sidebar).

- **Players listed Out or Suspended:** their own legs are skipped. **Day-to-day** players are flagged **GTD** and not auto-selected.
- **Teammates of a player who's out:** a two-channel model, fit on real absences. See **Injury model** below.
- **Columns:** **Inj** (GTD flag), **IB** (Injury Burden: how much injured teammates moved the projection; same numbers as the IB chart) and **Teammates out** (who and by how much).
- **Injuries tab:** every injured player grouped by team, with position, status (Out / GTD), ESPN's estimated return, his last game, and this season's games played and averages (MIN, PTS, REB, AST). Rows are red for out and amber for day-to-day. Each team card has an **Injury Burden (IB)** chart: the teammates whose projections rise most tonight, with a bar each for points, rebounds and assists (hover for the minutes change). ESPN's notes are at the bottom of the card. Filter by status, by team or player, or to just the teams on tonight's board.
- **Player lookup** includes the injury adjustment too, unless you type in a Minutes value (then you're setting the role yourself).
- **Overrides** (Lines & legs → Injury overrides) handle late scratches the report doesn't have yet, or players listed out who are actually playing.
- Turn it off with **Injury Burden** on the **Settings** tab.

Positions come from NBA.com when you click **Update NBA stats**. Until then, the injury report's positions are used for injured players and a stat-based guess for everyone else.

Remember that PrizePicks also knows about injuries announced before it set the line. The adjustment mainly keeps the model from disagreeing with the line for the wrong reason. The real opportunity is news that breaks after lines are posted.

## Matchups tab

One card per game on tonight's board (games that have started are left out): expected pace against the league, the mismatch (gap in the two teams' recent point differentials, and how much starters are trimmed for blowout risk), the defensive matchups that stand out (what each defense allows by position compared with the league), and a chart of the rotation players whose points, rebounds and assists move most from **pace, matchup and blowout risk**. Injuries aren't included there; they're on the Injuries tab. The same factors feed the ratings when **Pace & matchup** is on in the **Settings** tab.

## Injury model (the math)

**Research.** No public, verified formula exists for how a missing player's production is split among teammates; projection services keep theirs private. Well-supported findings:
- Minutes are the main lever.
- Extra usage costs a high-usage player much less efficiency than a role player, so missing shots flow to the existing main scorers (Dean Oliver / Eli Witus / Neil Paine skill curves).
- A big man's rebounds come largely out of teammates' totals.
- With/without samples are very noisy.

**What the data showed.** 577 games last season where exactly one rotation player sat:
- **Star out (20+ pts):** each of the top 3 remaining scorers took about +2 more shots (90% range +1.6 to +2.3), whatever their position. The bench got the extra minutes.
- **Role player out:** top scorers gained nothing. The bench absorbed his minutes at its usual rates.
- **Big out:** players with a similar role absorbed about 2x the minutes and points of players with different roles.

**Role similarity** (a measured "position"), from per-36 stats over both seasons:
- bigness = z(REB/36) + 0.5·z(BLK/36) − 0.3·z(3PA/36)
- handling = z(AST/36)
- Listed position nudges it: anyone listed C counts as a big.
- similarity = e^(−distance/3)

**Channel 1, minutes.** The missing player X's minutes go to teammate j in proportion to:
- w_j = similarity_j × (36 − j's current minutes)
- ΔMIN_j = MIN_X × w_j / Σw
- Every stat then changes by ΔMIN_j × j's per-minute rate.

**Channel 2, usage.**
- Excess shots = X's FGA − shots already covered by the replacement minutes.
- These go to j in proportion to (j's FGA + 0.3)^1.25 × similarity. The 1.25 power was fit on last season and was stable across both halves.
- Points = extra shots × j's points per shot × 0.7 (the cost of taking extra shots).
- 3PA and FTA follow the same idea (power 1 and 0, 75% re-taken).
- Assists go to ball handlers: (j's AST + 0.3)^0.5.
- Rebounds, blocks and steals move with the minutes (channel 1).

**Then:**
- **History:** blend in this season's real with/without results, weight n/(n+10), only for teammates who play 15+ minutes.
- **No double counting:** adjust only the share of j's baseline games that X played in, counting games on X's team only.
- **Calibration (retuned Nov 14):** how much of the estimate is kept depends on how many shots per game the team is missing (the out rotation players' recent field-goal attempts, added up): nothing at 10 or fewer, rising to 45% at 40+. In both seasons' backtests the estimate carried no signal when a low-usage player sat and was right about 40-50% of the way when 30+ shots were out; missing shots predicted this better than missing minutes. Rebound, block and steal parts are kept at 0.35 of that and assists at 0.6, because scoring is what really moves. Adjustments under 3% of a projection are still ignored (phased in to 8%). Average miss on affected player-games, none -> previous -> now: 3.615 -> 3.599 -> 3.589 (2025-26), 3.490 -> 3.465 -> 3.454 (2026-27).

**Validation.** Parameters were fit on 2025-26. Then 2026-27 games were projected using only earlier games (8,796 player-stat rows over 16 days), compared against the previous version:

| Case | No adjustment | Previous version | Two-channel model |
|---|---|---|---|
| Overall error (week A / week B) | 3.012 / 2.910 | 2.988 / 2.905 | 2.992 / 2.906 |
| Star out: top-3 scorers' shots | 3.49 | 3.28 | **3.16** |
| Big out: bigs' rebounds | 2.73 | 2.72 | **2.66** |
| Big out: bigs' PRA | 5.81 | 5.68 | **5.63** |

Overall it ties the previous version. It's better in the situations it was built for: scorers taking a star's shots regardless of position, and bigs replacing bigs.

## Daily use

1. **Sidebar → Update NBA stats.** Downloads this season's and last season's game logs from NBA.com (about a minute). Do this once a day, and after games finish so the Tracker can grade your picks.
2. **Lines & legs → Fetch PrizePicks board**, then **Fetch sportsbook odds**. If that fails (it's an unofficial feed), paste lines as CSV instead:
   ```
   player,stat,line
   Nikola Jokic,Pts+Rebs+Asts,50.5
   ```
   Stat names must match PrizePicks exactly (see `STAT_MAP` in `testudo/config.py`).
3. Look over the legs. Untick any affected by news the stats don't know about yet, such as a teammate ruled out or a minutes restriction.
4. **Lineups.** Compare entry types, pick Power or Flex and the number of picks, and review the lineups. Click **Save these lineups to the Tracker** for the ones you actually play. Lineups already in the Tracker are skipped. If fewer lineups are built than you asked for, the app explains which setting is limiting it.
5. **History.** Every line rated on the Lines & legs tab is saved automatically, one copy per day (re-loading the board updates a pick rather than duplicating it). Pick a day on the calendar to see every line: green where the model's pick was right, red where it was wrong, grey until the day's games are over and stats are updated. Use the **Count legs rated at or above** slider (default 55%) to choose which legs count: the top shows accuracy for just those legs, how many were correct, the model's average probability for them, and how many legs were counted. Legs below the slider stay in the table, uncolored.
6. **Tracker** (after games). Results are grouped by game day. To remove a lineup, tick **Delete** next to it and click the button that appears under that day (this is permanent). It also shows overall profit and the calibration table: whether legs the model called 60% actually hit about 60%.

## How the model works (v2, retuned Nov 14)

The **Quantitative Model** tab in the app has every formula and the test results. In short:

- **Minutes:** recency-weighted average of recent minutes (half-life 3 games; 3 beat 5 in both seasons' backtests).
- **Production:** each past game is rescaled to the projected minutes; a recency-weighted mean gives the projection. Last season's games count a quarter as much as this season's. It looks at each player's last 60 games by default; change that with **Games used** on the Settings tab (10-120).
- **Spread (how erratic a player is):** measured from the games as they were actually played, times 1.08. The old spread ignored swings in minutes, so real results varied 25-50% more than the model expected. Count stats keep half of their extra spread beyond a plain Poisson count.
- **Injured teammates:** see the injury sections above.
- **Tonight's game:** small multipliers for expected pace, what the opponent allows to the player's position group, and blowout risk for starters (`testudo/engine/matchup.py`). Together capped at 10%; usually under 3%. Needs the opponent, so it applies to fetched boards.
- **Trust in the line:** the projection is blended 65% of the way toward the average that would make the PrizePicks line an exact 50/50 (for lopsided stats that average sits a little above the line; pulling toward the raw line tilted picks toward Less). Goblin and demon lines are pulled toward the same player's standard line. The line already reflects injuries, news and sharp money that this model can't see, so a big gap between model and line is usually a model miss rather than an edge.
- **Probability:** a negative binomial distribution for low, lumpy stats (threes, blocks, steals, turnovers, etc.), a normal curve for the rest with a small shift toward "less" (players beat their own average only 46-49% of the time). Whole-number lines account for pushes.
- **Shrink:** probabilities are then pulled 40% toward 50%.
- **Lineups:** combines your best legs, keeps only positive expected-value combinations, and limits how many lineups any one player appears in (**Max lineups per player**) and how many legs come from one game.

**How it was tuned.** A walk-forward backtest over 2025-26 and 2026-27 (about 24,500 player-games per stat, every projection made only from earlier games; changes fit on 2025-26 and kept only if they also helped on 2026-27), plus a check on the 1,066 decided standard legs saved in History on Nov 13-14. On those real lines the new version is far less overconfident (96 legs rated 55%+ instead of 330; top rating 63% instead of 81%; log loss 0.696 instead of 0.707, where a coin flip is 0.693), but neither version has shown an edge over the lines yet: picks rated 55%+ hit under 50% on both days. Read **Prob** as a ranking and Model EV as optimistic until History has a few thousand graded legs.

**What the model still doesn't account for:** day-to-day players (only players listed OUT move teammates' projections), rest/back-to-backs, home court, and sportsbook spreads or totals. Sportsbook prices include all of these, which is why they get most of the weight when available.

## Desktop app

Double-click **Testudo** (the shortcut in the project folder) to open Testudo in its own window, with no browser, tabs or console. To pin it, drag it to the taskbar, or copy it to your desktop. It uses Windows' built-in WebView2, the engine inside Edge, and closing the window stops the app. `run.bat` still opens the app in your browser as before, and it's the one to use if something goes wrong, since it shows any errors.

The shortcut holds the full paths to this folder and to Python. If you move either, rebuild it with `.venv\Scripts\python launcher\make_shortcuts.py`.

## Files

```
app.py                  the app (run.bat starts this)
testudo/
  config.py             payouts, stat definitions, model defaults
  engine/               the math
    model.py              projections and probabilities
    adjust.py             teammate-out adjustment (Injury Burden)
    matchup.py            pace, opponent matchup and blowout-risk factors
    lineups.py            entry expected value and the lineup builder
  feeds/                outside data
    nba_stats.py          NBA.com box scores (nba_api) and the SQLite cache in data/nba.db
    prizepicks.py         PrizePicks board feed and CSV parsing
    odds.py               sportsbook odds from The Odds API, margin removal
    injuries.py           ESPN injury report: fetch, cache, statuses and overrides
  store/                what the app saves
    state.py              the last board, your ticks, controls and settings
    history.py            daily copy of every rated line, graded for the History tab
    tracker.py            saved lineups: grading and calibration
  ui/                   look and feel
    theme.css             colors, cards, buttons, chips (accent: Roman vermilion)
    charts.py             Injury Burden and Matchups charts
    tables.py             one alignment rule for every table
    math_tab.py           the Quantitative Model tab
assets/                 logo, browser-tab icon and the app icon (testudo-app.ico)
Testudo.lnk             the desktop-app shortcut (double-click or pin it)
launcher/               the desktop app: desktop.py (the window), make_shortcuts.py (rebuilds the shortcut)
data/                   your database and odds key (not in git)
.streamlit/config.toml  dark theme, accent color and fonts
```

## Troubleshooting

- **NBA stats download times out:** NBA.com is slow or rate-limiting. Wait a minute and retry. It works from home internet but often not from cloud servers or some VPNs.
- **"player not found in game logs":** the PrizePicks name didn't match NBA.com's spelling. Accents and Jr./III are already handled; for anything else, edit the name in your pasted CSV.
- **Payouts look wrong:** edit them under Payouts on the **Settings** tab, or permanently in `testudo/config.py`.
