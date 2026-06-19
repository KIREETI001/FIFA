# World Cup Oracle

A hybrid prediction engine for international football, built to forecast
1X2 (Home / Draw / Away) outcomes for the 2026 FIFA World Cup.

It blends two complementary models:

- **World Football Elo** — tournament-weighted Elo with a goal-difference
  multiplier and a host-nation home advantage.
- **Dixon-Coles** — a time-weighted bivariate-Poisson scoreline model with
  the classic low-score (tau) dependency correction.

The two are combined by a `HybridPredictor` (default 60% Dixon-Coles,
40% Elo), with automatic fallback to Elo-only when a team is unseen by
the goal model.

## Data

Match history is pulled from the
[martj42/international_results](https://github.com/martj42/international_results)
dataset and cached locally under `data/raw/results.csv`.

## Install

```bash
pip install -r requirements.txt
```

Python 3.12+ required.

## Run

Backtest the engine on the WC2026 matches actually played so far
(downloads live data on first run):

```bash
python -m wc_oracle.cli backtest
```

Predict a single fixture:

```bash
python -m wc_oracle.cli predict "Brazil" "Argentina"
python -m wc_oracle.cli predict "Spain" "France"
```

## Test

```bash
python -m pytest -q
```

## Layout

```
wc_oracle/
  types.py              # Outcome / Prediction value types
  data/
    sources.py          # cached downloader (martj42 results.csv)
    loader.py           # clean + parse match history
    worldcup.py         # WC2026 filter + host-advantage flag
  ratings/
    elo.py              # World Football Elo engine
  models/
    dixon_coles.py      # time-weighted Dixon-Coles goal model
    blend.py            # Elo + Dixon-Coles hybrid blender
  eval/
    metrics.py          # RPS / Brier / log-loss / accuracy
    backtest.py         # walk-forward (no-leakage) backtest
  cli.py                # backtest / predict entrypoints
```

## Modelling notes

The plan's first choice was to wrap `penaltyblog.models.DixonColesGoalModel`.
Its public API was confirmed to be
`DixonColesGoalModel(goals_home, goals_away, teams_home, teams_away, weights=...)`
with `.fit()` and `.predict(home, away)` returning a `FootballProbabilityGrid`
exposing `.home_win / .draw / .away_win`.

On small / sparse samples, however, penaltyblog's optimiser frequently
returns a degenerate score grid containing negative probabilities
(`ValueError: goal_matrix contains negative probabilities`). Per the
approved plan's escape hatch we ship a self-contained, numerically robust
Dixon-Coles (independent Poisson + attack/defence/home MLE via scipy plus
the tau low-score correction) behind the identical public interface.
