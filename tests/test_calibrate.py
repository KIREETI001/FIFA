import pytest
from wc_oracle.models.calibrate import Calibrator
from wc_oracle.types import Prediction


def _overconfident_preds(n: int):
    """Overconfident predictions that are often WRONG — T > 1 is optimal."""
    preds = []
    actuals = []
    outcomes = ["H", "D", "A"]
    for i in range(n):
        # Always predict H with 98% confidence, but actual cycles H/D/A
        preds.append(Prediction(0.98, 0.01, 0.01))
        actuals.append(outcomes[i % 3])
    return preds, actuals


def test_temperature_moves_toward_base_rates():
    preds, actuals = _overconfident_preds(60)
    cal = Calibrator().fit(preds, actuals)
    assert cal.fitted
    # T > 1 because predictions are overconfident relative to true outcomes
    assert cal._T > 1.0
    raw = Prediction(0.95, 0.03, 0.02)
    cal_pred = cal.apply(raw)
    # After calibration, max prob should be lower (less confident)
    assert cal_pred.p_home < raw.p_home


def test_sum_to_one_after_apply():
    preds, actuals = _overconfident_preds(60)
    cal = Calibrator().fit(preds, actuals)
    result = cal.apply(Prediction(0.6, 0.25, 0.15))
    assert abs(result.p_home + result.p_draw + result.p_away - 1.0) < 1e-6


def test_argmax_preserved():
    preds, actuals = _overconfident_preds(60)
    cal = Calibrator().fit(preds, actuals)
    raw = Prediction(0.7, 0.2, 0.1)
    result = cal.apply(raw)
    assert result.argmax() == raw.argmax() == "H"


def test_identity_when_too_few_samples():
    preds, actuals = _overconfident_preds(20)
    cal = Calibrator().fit(preds, actuals)
    assert not cal.fitted
    raw = Prediction(0.6, 0.25, 0.15)
    result = cal.apply(raw)
    assert result == raw
