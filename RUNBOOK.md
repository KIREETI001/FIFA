# World Cup Oracle — Operator Runbook (for non-coders)

A plain-English guide to what you have and the few buttons you can press. You do **not** need to read or write code.

## ✅ What's live right now

- **Dashboard (public, online):** https://dashboard-six-omega-15.vercel.app
  Shows every World Cup 2026 match we predicted, our win/draw/loss %, the actual result, and our accuracy.
- **Database:** your Supabase project *"KIREETI001's Project"* holds the matches, predictions, and scored results (tables prefixed `wco_`).
- **Prediction engine:** Python (`wc_oracle/`), 66 automated tests passing. Predicts any match; backtested leak-free.

## How it works (one picture)

```
free match data  →  Python engine (Elo + Dixon-Coles)  →  Supabase database  →  Vercel dashboard
                         every match scored on RPS (probability quality)
```

The math produces calibrated probabilities; the dashboard shows them and how we did.

## Honest expectations

- **~50–55% accuracy** is world-class for soccer — the bookmakers live there too. Anyone promising 70%+ is overfitting.
- We judge ourselves mainly on **RPS** (how good the *probabilities* are), not just win/lose. Current: **RPS 0.163 vs 0.188 baseline** on 28 matches — beating the baseline. The sample is small early on, so don't over-read single numbers.

---

## Things only YOU can do (each ~2–10 min, optional)

These need your accounts/keys, which the assistant can't create for you.

### 1. Turn on fully-automatic daily updates (push-button)
The dashboard updates itself once you wire the daily job. Steps:
1. Put this project on GitHub (a private repo is fine).
2. In the GitHub repo → **Settings → Secrets and variables → Actions**, add two secrets:
   - `SUPABASE_URL` = `https://kztlcqlbstexgcslwxhj.supabase.co`
   - `SUPABASE_SERVICE_KEY` = *(Supabase dashboard → Project Settings → API → `service_role` secret key — copy it)*
3. That's it. The workflow `.github/workflows/daily.yml` runs every day **and** gives you a **"Run workflow"** button in the Actions tab for an on-demand refresh.

> The `service_role` key is powerful — only ever paste it into GitHub Secrets (never the website / never share it).

### 2. (Optional) Enable the AI analyst layer
Adds injury/lineup/tactics reasoning that nudges predictions within ±10%.
- Get an Anthropic API key (cheap — fractions of a cent per match on Haiku).
- Add it as `ANTHROPIC_API_KEY` (GitHub Secret). The code (`wc_oracle/analyst/`) uses it automatically; without it, the engine simply runs on the math (no downside).

### 3. (Optional) Enable value-betting analysis
- Get a free key from the-odds-api.com.
- The betting math (`wc_oracle/betting/`) is built and tested: it finds bets where our probability beats the de-vigged bookmaker line, sizes them with quarter-Kelly (capped 2%), and tracks Closing Line Value. Wiring odds in is the next enhancement.

### 4. (Optional, recommended) Better live data
- A ~$19/mo **API-Football** key gives reliable upcoming fixtures + live results so the dashboard can also show **upcoming-match predictions**, not just the track record.

---

## Running it yourself locally (optional)

```bash
pip install -r requirements.txt

# Predict any match
python -m wc_oracle.cli predict "Spain" "France"

# Refresh predictions for played WC2026 matches (writes data/predictions_export.json;
# also writes to Supabase if SUPABASE_SERVICE_KEY is set)
python run_pipeline.py --print
```

## Where things are

| Piece | Location |
|---|---|
| Prediction engine | `wc_oracle/` |
| Daily pipeline | `run_pipeline.py` |
| Dashboard (Next.js) | `dashboard/` |
| Daily automation | `.github/workflows/daily.yml` |
| Design + research | `docs/superpowers/` |

## A note on cost
This was built in an assisted "full-speed" session, which is token-intensive. Day-to-day operation is cheap/free: the data sources are free, GitHub Actions is free for this, Supabase + Vercel free tiers are sufficient, and the optional AI analyst is fractions of a cent per match.
