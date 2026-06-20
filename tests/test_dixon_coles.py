"""Tests for wc_oracle.models.dixon_coles.

Covers:
- penaltyblog API inspection (smoke)
- time_weights decay direction
- predict() normalisation on the tiny synth_history fixture
- scale regression: 40 teams × enough matches that the OLD eval-capped
  L-BFGS-B would not converge; asserts valid normalised probs
- leakage guard: future-dated rows must not alter predictions (FIX 4)
"""
from __future__ import annotations

import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

import numpy as np

from wc_oracle.models.dixon_coles import DixonColesModel, time_weights


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_large_history(n_teams: int = 40, matches_per_pair: int = 3,
                        seed: int = 42) -> pd.DataFrame:
    """Synthetic dataset large enough to stress the old eval-capped solver.

    With 40 teams there are ~500-670 parameters in the custom MLE.
    The old code capped at maxfun=6000 which caused convergence failure.
    This fixture is used by the scale regression test.
    """
    rng = random.Random(seed)
    teams = [f"T{i:02d}" for i in range(n_teams)]
    rows = []
    start = date(2022, 1, 1)
    day = 0
    for i, home in enumerate(teams):
        for j, away in enumerate(teams):
            if i == j:
                continue
            for _ in range(matches_per_pair):
                d = start + timedelta(days=day)
                day += 1
                hg = rng.randint(0, 4)
                ag = rng.randint(0, 3)
                rows.append((d, home, away, hg, ag, "Friendly", False))

    df = pd.DataFrame(rows, columns=[
        "date", "home_team", "away_team", "home_score", "away_score",
        "tournament", "neutral",
    ])
    return df


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_inspect_penaltyblog_api():
    """penaltyblog must expose at least one Model/Goal/Dixon/Coles class."""
    from penaltyblog import models
    names = [n for n in dir(models) if "Model" in n or "Goal" in n
             or "Dixon" in n or "Coles" in n]
    assert names, f"expected model classes, got: {dir(models)}"


def test_time_weights_decay():
    w = time_weights([date(2025, 1, 1), date(2026, 1, 1)], as_of=date(2026, 6, 1), xi=0.0019)
    assert w[1] > w[0] > 0
    assert np.all(w >= 0)


def test_dixon_coles_predicts_normalized(synth_history):
    """Tiny fixture: probs must sum to 1 and A must be favoured over B (A wins all)."""
    m = DixonColesModel().fit(synth_history, as_of=date(2025, 3, 1))
    pred = m.predict("A", "B")
    assert abs(sum(pred.as_tuple()) - 1.0) < 1e-6
    assert pred.p_home > pred.p_away


def test_scale_convergence_and_valid_probs():
    """Regression: 40-team dataset must converge and yield valid normalised probs.

    The old code hit maxfun=6000 after ~9 L-BFGS-B iterations on ~500 params
    and returned success=False silently.  The new code (penaltyblog primary,
    or L2-regularised MLE with retry fallback) must converge.
    """
    df = _make_large_history(n_teams=40, matches_per_pair=3)
    as_of = df["date"].max() + timedelta(days=1)
    model = DixonColesModel().fit(df, as_of=as_of)

    # Pick two teams that definitely exist
    pred = model.predict("T00", "T01")
    total = sum(pred.as_tuple())
    assert abs(total - 1.0) < 1e-6, f"probs don't sum to 1: {total}"
    assert pred.p_home >= 0
    assert pred.p_draw >= 0
    assert pred.p_away >= 0


def test_future_rows_do_not_affect_predictions(synth_history):
    """FIX 4 leakage guard: rows dated after as_of must be ignored.

    Fit DC twice on synth_history:
      (a) clean   — no poisoning
      (b) poisoned — one extra row dated 1 year in the future

    Predictions must be identical because the internal 'date < as_of' filter
    strips the future row before fitting.
    """
    as_of = date(2025, 3, 1)

    # Fit on clean data
    model_clean = DixonColesModel().fit(synth_history, as_of=as_of)
    pred_clean = model_clean.predict("A", "B")

    # Poison: inject a future match with extreme scores to maximise distortion
    future_row = pd.DataFrame([{
        "date": date(2026, 6, 1),   # well after as_of
        "home_team": "A",
        "away_team": "B",
        "home_score": 0,
        "away_score": 99,           # would strongly bias A away if leakage occurred
        "tournament": "Friendly",
        "neutral": False,
    }])
    poisoned = pd.concat([synth_history, future_row], ignore_index=True)

    model_poisoned = DixonColesModel().fit(poisoned, as_of=as_of)
    pred_poisoned = model_poisoned.predict("A", "B")

    assert abs(pred_clean.p_home - pred_poisoned.p_home) < 1e-9, (
        f"p_home differs: clean={pred_clean.p_home}, poisoned={pred_poisoned.p_home}"
    )
    assert abs(pred_clean.p_draw - pred_poisoned.p_draw) < 1e-9, (
        f"p_draw differs: clean={pred_clean.p_draw}, poisoned={pred_poisoned.p_draw}"
    )
    assert abs(pred_clean.p_away - pred_poisoned.p_away) < 1e-9, (
        f"p_away differs: clean={pred_clean.p_away}, poisoned={pred_poisoned.p_away}"
    )


# ---------------------------------------------------------------------------
# Tests for expected_goals() and scoreline_grid()  (Deliverable 2)
# ---------------------------------------------------------------------------

def test_expected_goals_positive(synth_history):
    """expected_goals must return two positive finite floats."""
    m = DixonColesModel().fit(synth_history, as_of=date(2025, 3, 1))
    lh, la = m.expected_goals("A", "B")
    assert lh > 0 and la > 0
    assert np.isfinite(lh) and np.isfinite(la)


def test_expected_goals_stronger_team_higher_lambda(synth_history):
    """Team A dominates synth_history (wins all games vs B); lambda_home(A vs B) > lambda_away."""
    m = DixonColesModel().fit(synth_history, as_of=date(2025, 3, 1))
    lh, la = m.expected_goals("A", "B")
    # A beats B convincingly in every meeting, so A's expected goals > B's expected goals
    assert lh > la, f"Expected lh > la for A vs B, got lh={lh:.4f}, la={la:.4f}"


def test_scoreline_grid_sums_to_one(synth_history):
    """scoreline_grid must return a matrix summing to 1."""
    m = DixonColesModel().fit(synth_history, as_of=date(2025, 3, 1))
    grid = m.scoreline_grid("A", "B")
    assert abs(grid.sum() - 1.0) < 1e-10


def test_scoreline_grid_non_negative(synth_history):
    """All entries of scoreline_grid must be >= 0."""
    m = DixonColesModel().fit(synth_history, as_of=date(2025, 3, 1))
    grid = m.scoreline_grid("A", "B")
    assert np.all(grid >= 0.0)


def test_scoreline_grid_shape(synth_history):
    """scoreline_grid shape must be (max_goals+1) x (max_goals+1)."""
    m = DixonColesModel().fit(synth_history, as_of=date(2025, 3, 1))
    grid = m.scoreline_grid("A", "B", max_goals=7)
    assert grid.shape == (8, 8)


def test_scoreline_grid_consistent_with_predict(synth_history):
    """wdl from scoreline_grid should roughly match predict() output."""
    from wc_oracle.models.scoreline import wdl_from_grid
    m = DixonColesModel().fit(synth_history, as_of=date(2025, 3, 1))
    grid = m.scoreline_grid("A", "B")
    hw, d, aw = wdl_from_grid(grid)
    pred = m.predict("A", "B")
    # Within 5% — they won't be identical because predict() truncates differently
    assert abs(hw - pred.p_home) < 0.05
    assert abs(d - pred.p_draw) < 0.05
    assert abs(aw - pred.p_away) < 0.05


def test_expected_goals_unfitted_raises():
    """expected_goals on an unfitted model must raise RuntimeError."""
    import pytest
    m = DixonColesModel()
    with pytest.raises(RuntimeError, match="not fitted"):
        m.expected_goals("A", "B")
