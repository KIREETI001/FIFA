# Dashboard & Model Enhancement Research (2026-06-20)

Prioritized recommendations for the World Cup Oracle (Elo + Dixon-Coles) system. Sources cited inline.
**Status column:** ✅ building now · 🔑 needs a key/data the owner provides · 🧪 experimental/deferred.

## PART A — Dashboard / UX (what to SHOW)

| ID | Feature | Value | Status | Notes |
|----|---------|-------|--------|-------|
| A1 | Scoreline probability grid (most-likely exact scores) | High | ✅ | Dixon-Coles already computes the grid; just surface it. |
| A2 | Monte-Carlo bracket + win/advance probabilities | High | ✅ | The defining WC-dashboard feature (cf. 538, cup26matches.com). |
| A3 | Calibration / reliability plot | High | ✅ | Visual of Brier/RPS; predicted vs observed frequency. |
| A4 | Per-team Elo strength trend lines | High | ✅ | cf. ClubElo.com. |
| A5 | Group-stage simulated standings + qualification odds | High | ✅ | From the Monte-Carlo engine. |
| A6 | Model vs bookmaker odds + value-bet highlight | Med | 🔑 | Needs The Odds API key (free tier ~500/mo). |
| A7 | Recent form panel (last 5) | Med | ✅ | From martj42 results. |
| A8 | Biggest upsets predicted/occurred | Med | ✅ | From predictions+results. |
| A9 | Confidence intervals on predictions | Med | ✅ | From Monte-Carlo percentiles. |
| A10 | Last-updated / freshness timestamps | Med | ✅ done | Shipped. |
| A11 | Filtering / search | Low | ✅ | Group/team/round filters. |
| A12 | Head-to-head historical record | Low | ✅ | From martj42. |

## PART B — Model / compute layers (what to COMPUTE)

| ID | Layer | Value | Status | Notes |
|----|-------|-------|--------|-------|
| B1 | Probability calibration (isotonic/Platt) | High | ✅ | ~3–8% Brier improvement; cf. Wilkens 2026. |
| B2 | Monte-Carlo tournament simulation | High | ✅ | Lock played results, simulate remainder N times. |
| B3 | Dixon-Coles scoreline grid output | High | ✅ | Persist full P(i,j) grid + top scores. |
| B4 | Dixon-Coles time-decay weighting | High | ✅ have | `time_weights` already applied. |
| B5 | Market-odds blending (de-vig + ensemble) | High | 🔑 | Needs odds; `wc_oracle.betting` ready. |
| B6 | xG-based ratings | Med | 🧪 | Needs FBref/StatsBomb intl xG ingestion. |
| B7 | Squad market-value feature | Med | 🧪 | Transfermarkt CC0 dataset; name-join heavy. |
| B8 | Home/host advantage tuning | Med | ✅ have | host flag in Elo; tunable. |
| B9 | Momentum / form weighting | Med | ✅ have | form features in refiner. |
| B10 | Rest/travel/fatigue | Low | 🧪 | Schedule-derived; marginal. |
| B11 | Player availability / injuries | Low | 🔑 | Needs API-Football. |
| B12 | LLM qualitative adjuster | Low | 🔑 | `wc_oracle.analyst` ready; needs Anthropic key. |
| B13 | Ensemble / stacking | Med | ✅ have | blend + XGBoost refiner. |

## Top 5 highest-impact (free data)
1. **Monte-Carlo simulator + bracket/qualification UI** (B2+A2+A5) — biggest feature.
2. **Scoreline grid persist + heatmap** (B3+A1) — richest output, already computed.
3. **Isotonic calibration** (B1) — cheap, improves every metric.
4. **Calibration/reliability plot** (A3) — visual honesty.
5. **Elo trends + value-bet layer** (A4 + A6/B5 when odds key added).

## Key sources
- FiveThirtyEight WC methodology — fivethirtyeight.com/features/how-our-2018-world-cup-predictions-work
- cup26matches.com open model — github.com/Hicruben/world-cup-2026-prediction-model
- Dixon-Coles + xG — statsandsnakeoil.com/2018/06/22/dixon-coles-and-xg-together-at-last
- Calibration (Wilkens 2026) — journals.sagepub.com/doi/10.1177/22150218261416681
- ClubElo — clubelo.com ; eloratings.net
- ELO-Odds blending — pmc.ncbi.nlm.nih.gov/articles/PMC5988281
- The Odds API — the-odds-api.com ; FBref — fbref.com ; StatsBomb — github.com/statsbomb/open-data
