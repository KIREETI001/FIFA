# World Cup Oracle — Phase 2: Smarter Brain (Features + ML Refiner + Calibration)

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development or executing-plans. TDD, checkbox steps. Builds on the Phase 0–1 core engine already in `wc_oracle/`.

**Goal:** Improve prediction quality (target: lower RPS than the current Elo+Dixon-Coles baseline of RPS≈0.164) by adding leak-free form/momentum/rest features, an XGBoost refiner that feature-stacks the statistical outputs, probability calibration, and a best-effort squad-market-value feature.

**Architecture:** New `wc_oracle/features/` (engineered, strictly as-of features), `wc_oracle/models/refiner.py` (XGBoost multinomial over stacked features), `wc_oracle/models/calibrate.py` (probability calibration), and an updated ensemble path in `blend.py` / `backtest.py`. Everything trained walk-forward; no leakage; optimized/reported on RPS.

**Tech Stack:** adds `xgboost>=2.0`, `scikit-learn` (already present). Market-value sub-task adds nothing required (uses cached CSV/JSON downloads, best-effort).

## Global Constraints (inherit Phase 1's, plus)
- **No leakage:** every feature for a match uses only matches with `date < match.date`. Add an explicit leakage regression test for the feature builder.
- **Anti-overfit (few matches):** keep the engineered feature set small (~8–14 differential features), use XGBoost regularization (shallow trees, L2, subsample), and ALWAYS evaluate walk-forward. If the refiner does not beat the DC+Elo blend on walk-forward RPS, the ensemble must fall back to the blend (never ship a worse model).
- **Probabilities** sum to 1.0 (±1e-6), non-negative, no NaN.
- Outcome encoding `"H"/"D"/"A"`. Differential features expressed as home−away (or home/(home+away) ratios).
- TDD; `python -m pytest -q` green before each commit.

---

## File Structure (new/modified)
```
wc_oracle/
  features/
    __init__.py
    form.py          # rolling/EWMA form, goals, rest days — strictly as-of, leak-free
    assemble.py      # build a feature row (Elo + DC outputs + form [+ market value]) for a match
  models/
    refiner.py       # XGBoost multinomial refiner over assembled features
    calibrate.py     # probability calibration (multinomial Platt / temperature)
    ensemble.py      # combine DC+Elo blend with refiner, with walk-forward guardrail
  data/
    squads.py        # (best-effort) Wikipedia 2026 squads + transfermarkt CC0 valuations -> team value
  eval/
    backtest.py      # MODIFY: add a model-builder param so backtest can run blend vs refiner-ensemble
tests/
  test_form.py  test_assemble.py  test_refiner.py  test_calibrate.py
  test_ensemble.py  test_squads.py (best-effort)
```

---

### Task 1: Leak-free form / momentum / rest features

**Files:** Create `wc_oracle/features/__init__.py`, `wc_oracle/features/form.py`; Test `tests/test_form.py`

**Interfaces:**
- Produces `def team_form(history: pd.DataFrame, team: str, as_of: date, n: int = 5) -> dict` returning, computed ONLY from rows with `date < as_of` where `team` is home or away: `{"ppg": float, "gf_avg": float, "ga_avg": float, "form_pts": float (last n, EWMA), "rest_days": float (days since last match, capped 60), "matches_played": int}`. Empty history → neutral defaults (`ppg=1.0, gf_avg=1.2, ga_avg=1.2, form_pts=1.0, rest_days=30, matches_played=0`).
- Produces `def form_features(history, home, away, as_of, n=5) -> dict` returning home−away differentials: `{"ppg_diff","gf_diff","ga_diff","form_diff","rest_diff"}`.

- [ ] **Step 1: Failing test**
```python
# tests/test_form.py
from datetime import date
from wc_oracle.features.form import team_form, form_features

def test_team_form_is_as_of_only(synth_history):
    f = team_form(synth_history, "A", as_of=date(2025, 2, 15))
    assert f["matches_played"] >= 1
    assert f["ppg"] > 1.5            # A has been winning

def test_form_features_diff_sign(synth_history):
    d = form_features(synth_history, "A", "B", as_of=date(2025, 2, 15))
    assert d["ppg_diff"] > 0          # A stronger than B
    assert set(d) == {"ppg_diff","gf_diff","ga_diff","form_diff","rest_diff"}

def test_empty_history_neutral_defaults(synth_history):
    f = team_form(synth_history, "Nonexistent", as_of=date(2025,1,1))
    assert f["matches_played"] == 0 and f["ppg"] == 1.0
```

- [ ] **Step 2: Run → fail.** `python -m pytest tests/test_form.py -q`
- [ ] **Step 3: Implement** `form.py` — filter `history[history.date < as_of]`, select rows where team is home or away, compute points (3/1/0 from the team's perspective), goals for/against, EWMA over last `n` (most recent weighted higher), rest_days from max prior date to as_of (cap 60), counts. `form_features` calls `team_form` for both and subtracts.
- [ ] **Step 4: Run → pass.**
- [ ] **Step 5: Commit** `feat: leak-free form/rest features`

---

### Task 2: Feature assembly (stack Elo + DC + form)

**Files:** Create `wc_oracle/features/assemble.py`; Test `tests/test_assemble.py`

**Interfaces:**
- Consumes `EloEngine` (fit on `<as_of`), `DixonColesModel` (fit `as_of`), `form_features`, `host_advantage_flag`.
- Produces `def assemble_features(elo, dc, history, home, away, as_of, host_home) -> dict[str,float]` returning a flat numeric feature dict: `elo_diff` (elo.rating(home)+adv − elo.rating(away)), `elo_expected` (elo.expected), DC outputs `dc_p_home/dc_p_draw/dc_p_away` (from `dc.predict`, or the Elo-fallback prediction if DC lacks a team), the 5 `form_features`, and `host_home` (0/1). All floats. Stable key order via `FEATURE_KEYS: list[str]`.
- Produces `def features_to_vector(feats: dict) -> list[float]` using `FEATURE_KEYS` order.

- [ ] **Step 1: Failing test** — assert keys == FEATURE_KEYS, all values float, dc_* sum≈1, elo_diff sign correct for A vs B on synth.
- [ ] **Step 2: fail → Step 3: implement → Step 4: pass → Step 5: commit** `feat: feature assembly (Elo+DC+form stacking)`

---

### Task 3: XGBoost refiner

**Files:** Create `wc_oracle/models/refiner.py`; Test `tests/test_refiner.py`

**Interfaces:**
- Produces `class XGBRefiner` with:
  - `fit(self, X: list[list[float]], y: list[Outcome]) -> "XGBRefiner"` — XGBoost `multi:softprob`, 3 classes (H=0,D=1,A=2), anti-overfit params: `max_depth=3, n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, min_child_weight=5`. Stores label order.
  - `predict_one(self, x: list[float]) -> Prediction` — softprob → normalized `Prediction`.
- Anti-overfit/edge: if fewer than ~50 training rows or only one class present, raise `NotFittedEnoughError` (caller falls back to the blend).

- [ ] **Step 1: Failing test**
```python
# tests/test_refiner.py
import random, pytest
from wc_oracle.models.refiner import XGBRefiner, NotFittedEnoughError
from wc_oracle.types import Prediction

def test_refiner_learns_separable_signal():
    random.seed(0)
    X, y = [], []
    for _ in range(400):
        v = random.random()
        X.append([v, 1-v]); y.append("H" if v > 0.6 else ("A" if v < 0.4 else "D"))
    m = XGBRefiner().fit(X, y)
    p_hi = m.predict_one([0.95, 0.05]); p_lo = m.predict_one([0.05, 0.95])
    assert isinstance(p_hi, Prediction)
    assert p_hi.p_home > p_hi.p_away
    assert p_lo.p_away > p_lo.p_home
    assert abs(sum(p_hi.as_tuple()) - 1.0) < 1e-6

def test_refiner_raises_on_tiny_data():
    with pytest.raises(NotFittedEnoughError):
        XGBRefiner().fit([[0.5,0.5]]*3, ["H","D","A"])
```
- [ ] **Step 2: fail → 3: implement (add `xgboost` to requirements) → 4: pass → 5: commit** `feat: XGBoost refiner over stacked features`

---

### Task 4: Probability calibration

**Files:** Create `wc_oracle/models/calibrate.py`; Test `tests/test_calibrate.py`

**Interfaces:**
- Produces `class Calibrator` with `fit(self, probs: list[Prediction], actuals: list[Outcome]) -> "Calibrator"` and `apply(self, p: Prediction) -> Prediction`. Use small-data-safe **temperature scaling** on log-probabilities (single scalar T minimizing log-loss on the held-out set via scipy), then renormalize. If <30 calibration samples, `apply` is identity (`fitted=False`).
- Property: temperature scaling preserves arg-max ordering — assert in a test.

- [ ] Steps 1–5 — test: temperature on overconfident probs moves them toward base rates, sum=1, argmax preserved. Commit `feat: temperature-scaling calibrator`.

---

### Task 5: Ensemble + walk-forward guardrail + backtest integration

**Files:** Create `wc_oracle/models/ensemble.py`; Modify `wc_oracle/eval/backtest.py`; Test `tests/test_ensemble.py`

**Interfaces:**
- `def build_refiner_ensemble(history, as_of, *, w_dc=0.6, xi=0.0019)` — fits Elo + DC, assembles features for ALL training matches (`date<as_of`), fits `XGBRefiner` (falls back to blend if NotFittedEnough), returns a predictor `(home, away, host_home) -> Prediction` that blends refiner with DC (e.g., 0.5/0.5), else the plain blend.
- Modify `walk_forward(history, test_set, *, model="blend"|"refiner", ...)` to accept a `model` selector. Default stays `"blend"` so existing tests pass; add coverage for `"refiner"`.
- **Guardrail:** `def compare_models(history, test_set) -> dict` returns walk-forward summary for both `"blend"` and `"refiner"`; CLI uses whichever has lower RPS and prints both.

- [ ] Steps 1–5 — tests: refiner ensemble produces valid normalized preds on synth (or cleanly falls back); `walk_forward(model="refiner")` runs; `compare_models` returns both. Commit `feat: refiner ensemble + walk-forward model comparison`.

---

### Task 6 (BEST-EFFORT): Squad market-value feature

**Files:** Create `wc_oracle/data/squads.py`; Test `tests/test_squads.py`

> **Best-effort & bounded.** Squad market value is the strongest cheap player-quality signal (research: beats Elo/FIFA rankings). Data: Wikipedia "2026 FIFA World Cup squads" (CC BY-SA) + transfermarkt-datasets `player_valuations` (CC0). Name-matching is messy. **Timebox this.** If a reliable join isn't quick, ship `load_squad_values(...) -> {}` (feature omitted) and report the limitation — do NOT block Phase 2 on it.

**Interfaces:**
- `def load_squad_values(cache_dir) -> dict[str, float]` — national team → total/median squad market value (best-effort; cached). `{}` if unavailable.
- If values load: extend `assemble_features` to add `value_ratio = home_val/(home_val+away_val)` when both present (else neutral 0.5). Keep vector length consistent within a run.

- [ ] Steps 1–5 — test with an injected tiny value map that `value_ratio` computes correctly and is neutral when missing. Commit `feat: best-effort squad market-value feature`. Report how many of the 48 teams got values.

---

### Task 7: Re-verify (REAL data) + CLI

**Files:** Modify `wc_oracle/cli.py`
- [ ] `cmd_backtest` runs `compare_models` and prints BOTH blend and refiner walk-forward RPS/Brier/Acc on the 28 WC2026 matches, and states which wins.
- [ ] `python -m pytest -q` (all green; report counts).
- [ ] `python -m wc_oracle.cli backtest` — report REAL numbers for blend vs refiner; compare to Phase-1 RPS≈0.164. If refiner does NOT beat the blend on this tiny sample, say so honestly and keep blend as default (guardrail).
- [ ] Sample predictions "Brazil"/"Argentina" and "Spain"/"France".
- [ ] Commit `feat: phase-2 CLI comparison + verification`.

---

## Self-Review
- **Coverage:** form/rest (T1), feature stacking (T2), XGBoost refiner (T3), calibration (T4), ensemble+guardrail+backtest (T5), market value best-effort (T6), real re-verification (T7). Deferred (honest): deep chemistry (minutes-together, lineup consistency) — needs international lineup data not freely available; revisit with paid API. xG attacking/defensive quality — needs FBref/StatsBomb; later.
- **Leakage:** explicit as-of filter in T1 + leakage test; features assembled only from `date<as_of`; calibration fit on held-out only.
- **Overfit guard:** small feature set, regularized XGB, walk-forward, hard guardrail keeping the simpler blend if the refiner doesn't beat it.
- **Consistency:** `Prediction`/`Outcome` reused; `walk_forward` default `model="blend"` keeps Phase-1 tests green.
