# Barlay

Barlay is a personal tool that estimates the chance each PrizePicks NBA line goes **more** or **less**, then builds a set of diversified lineups and shows each one's expected return. It also tracks your saved lineups so you can see whether the probabilities hold up.

> Probabilities are model estimates, not guarantees. Even good lineups lose most of the time. Check that PrizePicks is legal where you live, and only play with money you can afford to lose.

## Setup (Windows, once)

1. Install **Python 3.11 or newer** from python.org. On the first installer screen, tick **"Add python.exe to PATH"**.
2. Double-click **`run.bat`** in this folder. The first run creates a virtual environment and installs the packages (a minute or two), then opens the app in your browser.

After that, `run.bat` just starts the app. To run it from a VS Code terminal instead:

```
.venv\Scripts\activate
streamlit run app.py
```

## Daily use

1. **Sidebar → Update NBA stats.** Downloads this season's and last season's game logs from NBA.com (about a minute). Do this once a day, and after games finish so the Tracker can grade your picks.
2. **Lines & legs → Fetch PrizePicks board.** If that fails (it's an unofficial feed), paste lines as CSV instead:
   ```
   player,stat,line
   Nikola Jokic,Pts+Rebs+Asts,50.5
   ```
   Stat names must match PrizePicks exactly (see `STAT_MAP` in `config.py`).
3. Look over the legs. Untick any affected by news the stats don't know about yet, such as a teammate ruled out or a minutes restriction.
4. **Lineups.** Compare entry types, pick Power or Flex and the number of picks, and review the lineups. Click **Save these lineups to the Tracker** for the ones you actually play. Lineups already in the Tracker are skipped. If fewer lineups are built than you asked for, the app explains which setting is limiting it.
5. **Tracker** (after games). Results are grouped by game day. To remove a lineup, tick **Delete** next to it and click the button that appears under that day (this is permanent). It also shows overall profit and the calibration table: whether legs the model called 60% actually hit about 60%.

## How the model works (v1)

- **Minutes:** recency-weighted average of recent minutes.
- **Production:** each past game is rescaled to the projected minutes. A recency-weighted mean and spread of those games give the projection. Last season's games count a quarter as much as this season's, so role changes show up quickly.
- **Trust in the line:** the projection is blended halfway toward the PrizePicks line before computing probabilities. The line already reflects injuries, news and sharp money that this model can't see, so a big gap between model and line is usually a model miss rather than an edge.
- **Probability:** a negative binomial distribution for low, lumpy stats (threes, blocks, steals, turnovers, etc.), a normal curve for the rest. Whole-number lines account for pushes.
- **Shrink:** probabilities are then pulled 20% toward 50% because simple models are overconfident. Only lower this once the Tracker shows good calibration over a few hundred legs.
- **Lineups:** combines your best legs, keeps only positive expected-value combinations, and limits how often any leg repeats and how many legs come from one game.

**What it doesn't account for yet:** injuries and teammates sitting, opponent defense, pace, rest/back-to-backs, blowout risk from the point spread, and sportsbook lines. These are the next things to add. Comparing with sportsbook odds is the most valuable of them.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit interface |
| `config.py` | Payouts, stat definitions, model defaults |
| `data.py` | NBA.com download (nba_api) and SQLite cache in `data/nba.db` |
| `lines.py` | PrizePicks board feed and CSV parsing |
| `model.py` | Projections and probabilities |
| `lineups.py` | Entry expected value and the lineup builder |
| `tracker.py` | Saving, grading and calibration |
| `.streamlit/config.toml` | Dark theme and fonts |

## Troubleshooting

- **NBA stats download times out:** NBA.com is slow or rate-limiting. Wait a minute and retry. It works from home internet but often not from cloud servers or some VPNs.
- **"player not found in game logs":** the PrizePicks name didn't match NBA.com's spelling. Accents and Jr./III are already handled; for anything else, edit the name in your pasted CSV.
- **Payouts look wrong:** edit them in the sidebar's Payouts box, or permanently in `config.py`.
