# Which first-half hitting stats should a team trust at the trade deadline?

**Read the result:** [First-Half Hitting Stats Memo.pdf](First-Half%20Hitting%20Stats%20Memo.pdf) (two pages)

First-half expected wOBA (xwOBA) predicted second-half wOBA better than wOBA did in all 11 seasons
from 2015 to 2026 (2020 left out). Adding wOBA, strikeout rate and walk rate to it gave no measurable gain.
The edge was much smaller in 2026, the held-out test season, and one season is too few hitters to call it certain.

## Method

- **Data:** Statcast pitch-level records from pybaseball, one row per plate appearance.
- **Halves:** through June 30 and from July 1, with 200+ plate appearances in each. This matches
  [Alex Chamberlain's 2018 FanGraphs study](https://fantasy.fangraphs.com/the-in-season-predictiveness-of-xwoba).
- **Build:** 2015–2025. Each season is forecast by a model that never saw it.
- **Test:** 2026. `build` never uses 2026 rows and writes `output/locked_model.json`; `test` won't run without it.
- **Added late:** the "last season's xwOBA" model came from the 2015–2025 robustness run. It was locked before 2026 was scored.
- **wOBA weights:** one fixed set for all years (.7 walk and hit by pitch, .9 single, 1.25 double, 1.6 triple, 2.0 home run).
  Stats are compared with that year's league average, so yearly weight changes matter little.
  Season totals match Savant's published ones (`output/data_check.csv`).
- **Caveat:** xwOBA values are the ones Savant serves today, which may differ slightly from what was shown at the time.

## Run it

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python src/pull_data.py       # about 10-20 minutes, cached after that
.venv\Scripts\python src/build_halves.py    # hitter halves + check against Savant
.venv\Scripts\python src/analyze.py build   # replicate, compare, lock the model (2015-2025)
.venv\Scripts\python src/robustness.py      # other split dates, PA minimums, last season
.venv\Scripts\python src/analyze.py test    # score 2026
.venv\Scripts\python src/context.py         # flagged-hitter numbers for the memo
.venv\Scripts\python src/memo.py            # chart + PDF (needs Edge or Chrome)
.venv\Scripts\python src/test_analyze.py    # checks on simulated hitters
```
