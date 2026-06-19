from datetime import date
import pytest
from wc_oracle.models.ensemble import build_refiner_ensemble
from wc_oracle.eval.backtest import walk_forward, compare_models
from wc_oracle.types import Prediction


def test_build_refiner_ensemble_returns_callable(synth_history):
    """build_refiner_ensemble returns a callable that produces valid Predictions."""
    predictor = build_refiner_ensemble(synth_history, as_of=date(2025, 2, 15))
    pred = predictor("A", "B", False)
    assert isinstance(pred, Prediction)
    assert abs(pred.p_home + pred.p_draw + pred.p_away - 1.0) < 1e-6
    assert pred.p_home >= 0 and pred.p_draw >= 0 and pred.p_away >= 0


def test_walk_forward_refiner_runs(synth_history):
    """walk_forward with model='refiner' should run without error."""
    test = synth_history.iloc[4:].copy()  # last 2 rows as test
    history = synth_history.iloc[:4].copy()
    result = walk_forward(history, test, model="refiner")
    assert "summary" in result
    assert "rows" in result
    assert result["summary"]["n"] >= 0


def test_walk_forward_blend_default_unchanged(synth_history):
    """Default model='blend' must still work (existing test contract)."""
    test = synth_history.iloc[4:].copy()
    history = synth_history.iloc[:4].copy()
    result = walk_forward(history, test)
    assert result["summary"]["n"] >= 0


def test_compare_models_returns_winner(synth_history):
    """compare_models returns dict with blend, refiner keys and a winner."""
    test = synth_history.iloc[4:].copy()
    history = synth_history.iloc[:4].copy()
    result = compare_models(history, test)
    assert "blend" in result
    assert "refiner" in result
    assert result["winner"] in ("blend", "refiner")
