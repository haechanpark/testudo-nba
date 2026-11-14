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
2. Paste it in the sidebar under **Sportsbook odds → API key** and click **Save key**. It's stored in `data/odds_api_key.txt`, which is excluded from GitHub.
3. After loading PrizePicks lines, pick which stats to price and click **Fetch sportsbook odds**. Each stat costs about 1 credit per game, so 10 games × 5 stats ≈ 50 credits.

How it's used: each book's over/under prices are converted to fair probabilities (the book's margin removed). If a book's line differs from PrizePicks' (for example 26.5 vs. 24.5), the app works out the projection that book's price implies and reads off the probability at the PrizePicks line. The books' consensus is blended with the model: 70% books / 30% model by default (**Trust in sportsbooks** in the Model settings).

Books don't offer every PrizePicks stat. FG attempted, 3-PT attempted and Fantasy Score usually have no sportsbook line, so those legs stay model-only. With **Require sportsbook odds** ticked, they aren't auto-selected.

## Injuries

Testudo reads ESPN's public injury report automatically (once per session, and again with **Update injury report** in the sidebar).

- **Players listed Out or Suspended:** their own legs are skipped. **Day-to-day** players are flagged **GTD** and not auto-selected.
- **Teammates of a player who's out:** a two-channel model, fit on real absences. See **Injury model** below.
- **Columns:** **Inj** (GTD flag), **Inj adj** (how much injured teammates moved the projection) and **Teammates out** (who and by how much).
- **Injuries tab:** every injured player grouped by team, with position, status (Out / GTD), ESPN's estimated return, his last game, and this season's games played and averages (MIN, PTS, REB, AST). Rows are red for out and amber for day-to-day. Each team card has an **Injury Burden (IB)** chart: the teammates whose projections rise most tonight, with a bar each for points, rebounds and assists (hover for the minutes change). ESPN's notes are at the bottom of the card. Filter by status, by team or player, or to just the teams on tonight's board.
- **Player lookup** includes the injury adjustment too, unless you type in a Minutes value (then you're setting the role yourself).
- **Overrides** (Lines & legs → Injury overrides) handle late scratches the report doesn't have yet, or players listed out who are actually playing.
- Turn it off with **Adjust for injured teammates** under Model settings.

Positions come from NBA.com when you click **Update NBA stats**. Until then, the injury report's positions are used for injured players and a stat-based guess for everyone else.

Remember that PrizePicks also knows about injuries announced before it set the line. The adjustment mainly keeps the model from disagreeing with the line for the wrong reason. The real opportunity is news that breaks after lines are posted.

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
- **Calibration:** ignore adjustments under 3% of a projection, phase in to 8%, keep 40%. The raw estimate overshot by about 2.5×, just as the first version did.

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
   Stat names must match PrizePicks exactly (see `STAT_MAP` in `config.py`).
3. Look over the legs. Untick any affected by news the stats don't know about yet, such as a teammate ruled out or a minutes restriction.
4. **Lineups.** Compare entry types, pick Power or Flex and the number of picks, and review the lineups. Click **Save these lineups to the Tracker** for the ones you actually play. Lineups already in the Tracker are skipped. If fewer lineups are built than you asked for, the app explains which setting is limiting it.
5. **History.** Every line rated on the Lines & legs tab is saved automatically, one copy per day (re-loading the board updates a pick rather than duplicating it). Pick a day on the calendar to see every line: green where the model's pick was right, red where it was wrong, grey until the day's games are over and stats are updated. Use the **Count legs rated at or above** slider (default 55%) to choose which legs count: the top shows accuracy for just those legs, how many were correct, the model's average probability for them, and how many legs were counted. Legs below the slider stay in the table, uncolored.
6. **Tracker** (after games). Results are grouped by game day. To remove a lineup, tick **Delete** next to it and click the button that appears under that day (this is permanent). It also shows overall profit and the calibration table: whether legs the model called 60% actually hit about 60%.

## How the model works (v1)

- **Minutes:** recency-weighted average of recent minutes.
- **Production:** each past game is rescaled to the projected minutes. A recency-weighted mean and spread of those games give the projection. Last season's games count a quarter as much as this season's, so role changes show up quickly.
- **Trust in the line:** the projection is blended halfway toward the PrizePicks line before computing probabilities. The line already reflects injuries, news and sharp money that this model can't see, so a big gap between model and line is usually a model miss rather than an edge.
- **Probability:** a negative binomial distribution for low, lumpy stats (threes, blocks, steals, turnovers, etc.), a normal curve for the rest. Whole-number lines account for pushes.
- **Shrink:** probabilities are then pulled 20% toward 50% because simple models are overconfident. Only lower this once the Tracker shows good calibration over a few hundred legs.
- **Lineups:** combines your best legs, keeps only positive expected-value combinations, and limits how many lineups any one player appears in (**Max lineups per player**, default 3) and how many legs come from one game.

**What the model itself doesn't account for yet:** injuries and teammates sitting, opponent defense, pace, rest/back-to-backs and blowout risk. Sportsbook prices already include all of these, which is why they get most of the weight when available.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit interface |
| `config.py` | Payouts, stat definitions, model defaults |
| `data.py` | NBA.com download (nba_api) and SQLite cache in `data/nba.db` |
| `lines.py` | PrizePicks board feed and CSV parsing |
| `injuries.py` | ESPN injury report: fetch, cache, statuses and overrides |
| `adjust.py` | Teammate-out adjustment (positions, redistribution, history, calibration) |
| `odds.py` | Sportsbook odds from The Odds API, margin removal |
| `model.py` | Projections and probabilities |
| `lineups.py` | Entry expected value and the lineup builder |
| `tracker.py` | Saving, grading and calibration |
| `history.py` | Daily copy of every rated line, graded for the History tab |
| `assets/` | Logo (top-left corner) and browser-tab icon |
| `.streamlit/config.toml` | Dark theme, accent color and fonts (the previous look is noted at the top) |

## Troubleshooting

- **NBA stats download times out:** NBA.com is slow or rate-limiting. Wait a minute and retry. It works from home internet but often not from cloud servers or some VPNs.
- **"player not found in game logs":** the PrizePicks name didn't match NBA.com's spelling. Accents and Jr./III are already handled; for anything else, edit the name in your pasted CSV.
- **Payouts look wrong:** edit them in the sidebar's Payouts box, or permanently in `config.py`.
