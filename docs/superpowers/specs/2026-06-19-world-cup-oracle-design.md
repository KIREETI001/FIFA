# World Cup Oracle — Design Spec

- **Date:** 2026-06-19
- **Status:** Approved (design); pending implementation plan
- **Owner:** Kireeti (newcomer to soccer; minimal coding — system must be push-button)
- **Tournament context:** FIFA World Cup 2026 (USA/Canada/Mexico), 48 teams, 104 matches, group stage in progress as of 2026-06-19 (~32 matches already played), final 2026-07-19.

## 1. Summary

World Cup Oracle is a **hybrid soccer match-prediction system**. A proven statistical/ML core produces calibrated Win/Draw/Loss probabilities; an LLM "analyst" layer adjusts them with qualitative signal (injuries, lineups, tactics, motivation) it can't be left to invent. It learns continuously by scoring every finished match against its own prediction and recalibrating. Results surface on an automated Next.js dashboard. A later phase adds value-betting against bookmaker odds.

**One-line thesis (from research):** *the math owns the probability; the AI adds what the math can't see.*

## 2. Goals & non-goals

### Goals
- Predict the most likely outcome (W/D/L) of WC 2026 matches at a **realistic, world-class ~50–55% accuracy**, with **calibrated** probabilities (a "70%" means 70%).
- Be **transparent**: every prediction comes with a plain-English rationale so a newcomer learns *why*.
- **Multi-layered analysis**: team strength, goal model, ML refinement, player-level quality, team coordination/chemistry, market signal, and qualitative LLM analysis.
- **Push-button**: after one-time key setup, it runs daily on its own; the owner does nothing.
- **Continuous learning**: walk-forward recalibration + an LLM "lessons learned" memory.
- **Phase 2:** identify positive-value bets vs. bookmaker odds and track Closing Line Value (CLV).

### Non-goals
- Not aiming to "beat the bookies" reliably in v1 — that is the hard Phase-2 stretch goal, not the success bar.
- No heavyweight reinforcement learning (overfits on the tiny number of WC matches).
- No live in-play/minute-by-minute prediction in v1 (pre-match only).
- No real-money automation; betting layer outputs *recommendations*, never places bets.

### Success criteria
- Core engine backtests on the ~32 already-played WC 2026 matches with **RPS/Brier at or near the bookmaker baseline**.
- Dashboard shows upcoming predictions + a self-updating accuracy scorecard.
- Daily cron runs unattended end-to-end.

## 3. Architecture — the 6-layer prediction brain

Pipeline: **Free data → Python engine (daily) → Supabase (Postgres) → Next.js dashboard (Vercel)**.

The engine stacks six layers; each later layer *refines* the previous probability rather than replacing it.

1. **Elo strength prior** — World Football Elo (international-appropriate: World Cup K-weighting, goal-difference multiplier, +100 home only for host home games, shootout = draw). Add Glicko-style uncertainty inflation for teams idle since last tournament. Output: `elo_diff`, rating uncertainty.
2. **Dixon-Coles goals model** (`penaltyblog`) — time-weighted (exp decay ~1yr half-life) with the low-score correlation term that fixes draw under-prediction. Output: λ_home, λ_away → full scoreline grid → W/D/L probabilities. Home term zeroed for neutral (non-host) venues. **This is the probabilistic core.**
3. **ML refiner** — XGBoost (multinomial, optimized for RPS) using **feature stacking**: Elo + Dixon-Coles outputs injected as features alongside form (EWMA + rolling), rest days/congestion, venue/host flag, FIFA-ranking diff, stage. All features computed strictly pre-kickoff (no leakage), expressed as home−away differentials.
4. **Player + coordination layer** (the differentiator; ~10 *relative* features, PCA/ablation-guarded to avoid overfitting):
   - Quality: squad **market-value** strength ratio (log), attacking quality (Σ npxG+xAG of XI), defensive/GK quality.
   - Availability: **value-share of available players** (continuous penalty for missing stars).
   - Coordination/chemistry: **lineup consistency** (Jaccard vs prior XIs), **shared minutes together**, **squad stability** (overlapping tenure), **manager tenure** (log days), **# club-teammate pairs** in the squad (instant-chemistry proxy for international football).
5. **Market blend** — de-vig bookmaker odds (multiplicative default; Shin/power for favorite-longshot bias) → fair probabilities; add as a feature and shrink toward the market so we only deviate with real signal.
6. **LLM analyst (Claude)** — anchored on the stat/market probability, returns a **bounded adjustment** (e.g. ±10pp) via strict JSON tool-use (reasoning-then-number): `{key_signals[], rationale, prior_prob, adjustment, final_prob, confidence_band}`. Constrained to *orthogonal, time-sensitive* info (confirmed injuries/lineups, congestion, motivation); instructed to return zero adjustment when info is already priced in. Output ensembled over N samples + a supervisor reconcile.

**Final step:** calibrate (Platt/temperature scaling, small-data-safe; renormalize to sum 1) → final probabilities + confidence band + rationale. Knockout fixtures: predict 90-min W/D/L, then collapse draw mass via a separate ET/penalty sub-model; run 10k Monte-Carlo bracket simulations for advancement/title odds.

## 4. Data plan (free-first; $0 to start)

| Need | Free source (start) | License | Paid upgrade (later) |
|---|---|---|---|
| Training history (~50k internationals) | Kaggle *martj42* intl results 1872→present | CC0 | — |
| WC 2026 fixtures/results | openfootball/worldcup.json (no key) + football-data.org (`WC`) | CC0 / free | **API-Football ~$19/mo** (reliable live, stable IDs) — *best first upgrade* |
| Advanced stats / xG | FBref (via `worldfootballR`/`soccerdata`), StatsBomb open data | ToS-bounded / NC | Opta (enterprise — skip) |
| Player market values | transfermarkt-datasets / Kaggle player-scores | CC0 | — |
| Squads (48×26) | Wikipedia "2026 WC squads" (MediaWiki API) | CC BY-SA | — |
| Injuries / lineups | Free trackers (ESPN/SportsGambler) + manual overrides | restricted | API-Football / SportMonks |
| Betting odds | The Odds API free tier (`soccer_fifa_world_cup`) + football-data.co.uk historical | free/commercial | **The Odds API $30/mo** (live closing lines) — *Phase 2* |

Respect licenses: any *published* training data restricted to CC0 sources. Treat injury/news feeds as low-confidence; allow manual overrides for high-profile absences.

## 5. Learning / adaptive loop

- **Walk-forward (expanding window)**: train on all data strictly before each match; predict; after the result, score (RPS/Brier/log-loss/correct); **recalibrate after each matchday**. Never shuffle (avoids temporal leakage).
- **LLM lessons-learned memory**: after each round, Claude reviews the biggest misses and records patterns to feed the next round's analyst prompt.
- **First real test**: backtest on the ~32 already-played WC 2026 matches, model frozen on strictly-prior data; use them to tune the host-advantage term before forecasting remaining rounds.

## 6. Betting layer (Phase 2)

De-vig odds → bet only when **both** `final_prob > fair_implied_prob` **and** `EV = final_prob × decimal_odds − 1 > ~2–3%` → stake **quarter-Kelly, capped at 2%** of bankroll → bet early (edge lives in open→close gap) → **primary metric = CLV** over 100+ bets. Realistic target ~2–3% yield; recommendations only, never auto-placed.

## 7. Tech stack & push-button automation

- **Engine:** Python 3.12 — `pandas`, `penaltyblog` (Dixon-Coles/bivariate Poisson, ratings, odds tools), `xgboost`, `scikit-learn` (calibration, metrics), `requests`/`httpx`, `supabase-py`.
- **Automation:** **GitHub Actions cron** (daily `schedule:` + `workflow_dispatch:` manual button) — free, runs Python natively, web-based logs/re-run. The backbone of "push-button".
- **Storage:** **Supabase (Postgres)**, 6 tables: `teams`, `players`, `matches`, `features`, `predictions`, `prediction_results`. Idempotent `.upsert()` writes (service-role key, server-side).
- **Dashboard:** **Next.js (App Router) + Vercel + Tremor** (charts on Recharts). Reads Supabase via `@supabase/supabase-js` (anon key + RLS, read-only). Views: upcoming fixtures with W/D/L bars, accuracy KPI strip, prediction-vs-actual table, group standings, bracket.
- **Secrets:** GitHub Actions Secrets (service key, data API keys, later Anthropic key) + Vercel env vars (anon key only). Rule: *service key = backend/GitHub only; anon key = website.*
- **LLM runtime:** start free/interactive (run analyst on demand in Claude Code); flip to automated by adding `ANTHROPIC_API_KEY`. Model: **Claude Haiku 4.5** batched + prompt-cached (~sub-cent/match); escalate flagged high-stake fixtures to **Sonnet 4.6**.

## 8. Build phases

- **Phase 0** — Repo scaffold, Supabase schema, load historical data.
- **Phase 1** — Elo + Dixon-Coles core → first predictions, backtested on the 32 played matches. *(First visible output.)*
- **Phase 2** — ML refiner + player/coordination features + calibration.
- **Phase 3** — Next.js dashboard live on Vercel.
- **Phase 4** — LLM analyst layer (interactive → automated).
- **Phase 5** — Betting/value layer + CLV tracking.
- **Phase 6** — Automated daily cron + learning loop self-running.

## 9. Evaluation

- **Headline metric: Ranked Probability Score (RPS)** (W/D/L is ordinal). Plus Brier, log-loss, accuracy (sanity only), and reliability diagrams/ECE for calibration. Betting: ROI + **CLV**.
- **Protocol: expanding-window walk-forward** over the international corpus; **validate only on World Cup matches**; live held-out test = already-played WC 2026 games (frozen on prior data).
- Baseline to beat: the **de-vigged bookmaker closing line**. Beating it is the bar for "real edge."

## 10. Risks & guardrails

| Risk | Guardrail |
|---|---|
| Data leakage (the #1 killer) | All features pre-kickoff; lag rolling windows; walk-forward only; fit scalers/encoders on train fold only. |
| Overfitting on few matches | Train broad (all internationals), validate narrow (WC); ~10 differential features; PCA + ablation; regularization. |
| Draw under-prediction | Dixon-Coles ρ correction; calibrate explicitly on draw frequency (~25%). |
| LLM overconfidence | LLM adjusts (bounded), never generates; reasoning-then-number JSON; ensemble + recalibrate before use. |
| Ignoring the market | Always include de-vigged odds as feature/benchmark; deviate only with justification. |
| Injury/lineup feed unreliability | Treat as low-confidence; manual overrides; modest feature weight. |
| Over-promising accuracy | Dashboard honestly reports RPS/Brier/CLV vs. bookies; ~50–55% is the ceiling. |

## 11. Realistic expectations

~50–55% outcome accuracy is the world-class ceiling for 3-way soccer prediction; bookmakers live in the same band. Any claim of 70%+ is overfit. The system's real value is **calibrated probabilities + transparent reasoning** (the "learn the game" goal), measured honestly every match.

## References (research, 2026-06-19)

Key tools/sources surfaced by deep research: `penaltyblog`, `soccerdata`/`worldfootballR`, `socceraction` (VAEP/xT); World Football Elo (eloratings.net), 538 SPI methodology, Dixon-Coles (1997), Karlis-Ntzoufras bivariate Poisson; Constantinou-Fenton RPS; sklearn calibration; LLM-as-adjuster pattern (Halawi et al. NeurIPS 2024; "Wisdom of the Silicon Crowd"); devig/Kelly/CLV betting fundamentals; data: Kaggle martj42, openfootball, football-data.org, FBref/StatsBomb, transfermarkt-datasets, The Odds API; stack: GitHub Actions cron, Supabase, Next.js/Vercel/Tremor. Full source URLs retained in research notes.
