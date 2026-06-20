from __future__ import annotations

import numpy as np
import pytest

from wc_oracle.models.calibrate import Calibrator, IsotonicCalibrator
from wc_oracle.types import Prediction, Outcome
from wc_oracle.eval.metrics import brier


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_pred(ph: float, pd: float, pa: float) -> Prediction:
    return Prediction(ph, pd, pa)


# ---------------------------------------------------------------------------
# 1. Identity when fewer than 30 samples
# ---------------------------------------------------------------------------

def test_isotonic_identity_below_threshold() -> None:
    rng = np.random.default_rng(42)
    preds: list[Prediction] = []
    actuals: list[Outcome] = []
    outcomes: list[Outcome] = ["H", "D", "A"]
    for _ in range(29):
        r = rng.dirichlet([1, 1, 1])
        preds.append(Prediction(float(r[0]), float(r[1]), float(r[2])))
        actuals.append(outcomes[rng.integers(3)])

    cal = IsotonicCalibrator().fit(preds, actuals)
    assert not cal.fitted

    probe = _make_pred(0.6, 0.25, 0.15)
    result = cal.apply(probe)
    assert result is probe, "apply() must return the original prediction when not fitted"


# ---------------------------------------------------------------------------
# 2. Output always sums to 1.0 after fitting
# ---------------------------------------------------------------------------

def test_isotonic_sums_to_one() -> None:
    rng = np.random.default_rng(42)
    outcomes: list[Outcome] = ["H", "D", "A"]
    preds: list[Prediction] = []
    actuals: list[Outcome] = []
    for _ in range(80):
        r = rng.dirichlet([2, 1, 1])
        preds.append(Prediction(float(r[0]), float(r[1]), float(r[2])))
        actuals.append(outcomes[rng.integers(3)])

    cal = IsotonicCalibrator().fit(preds, actuals)
    assert cal.fitted

    test_inputs = [
        _make_pred(0.5, 0.3, 0.2),
        _make_pred(0.8, 0.1, 0.1),
        _make_pred(0.1, 0.1, 0.8),
        _make_pred(1 / 3, 1 / 3, 1 / 3),
        _make_pred(0.01, 0.01, 0.98),
    ]
    for p in test_inputs:
        out = cal.apply(p)
        total = out.p_home + out.p_draw + out.p_away
        assert abs(total - 1.0) < 1e-6, (
            f"Probabilities must sum to 1.0, got {total} for input {p}"
        )


# ---------------------------------------------------------------------------
# 3. Lowers Brier score on overconfident data
# ---------------------------------------------------------------------------

def test_isotonic_lowers_brier_on_overconfident_data() -> None:
    rng = np.random.default_rng(42)
    n_total = 200
    n_train = 150
    n_test = 50

    # "Model" always predicts high confidence for H, but true rate is only ~55% H
    # True distribution: H=55%, D=25%, A=20%
    true_probs = [0.55, 0.25, 0.20]
    outcome_choices: list[Outcome] = ["H", "D", "A"]
    true_outcomes: list[Outcome] = [
        outcome_choices[i]
        for i in rng.choice(3, size=n_total, p=true_probs)
    ]

    # Overconfident model always says (0.9, 0.05, 0.05)
    model_preds = [_make_pred(0.9, 0.05, 0.05)] * n_total

    train_preds = model_preds[:n_train]
    train_actuals = true_outcomes[:n_train]
    test_preds = model_preds[n_train:]
    test_actuals = true_outcomes[n_train:]

    cal = IsotonicCalibrator().fit(train_preds, train_actuals)
    assert cal.fitted, "Should fit successfully with 150 samples"

    uncal_brier = float(np.mean([brier(p, a) for p, a in zip(test_preds, test_actuals)]))
    cal_brier = float(
        np.mean([brier(cal.apply(p), a) for p, a in zip(test_preds, test_actuals)])
    )

    assert cal_brier < uncal_brier, (
        f"Calibrated Brier ({cal_brier:.4f}) should be less than "
        f"uncalibrated ({uncal_brier:.4f}) on overconfident data"
    )


# ---------------------------------------------------------------------------
# 4. Pulls overconfident p_home toward observed frequency
# ---------------------------------------------------------------------------

def test_isotonic_pulls_toward_observed_frequency() -> None:
    rng = np.random.default_rng(42)
    n = 200

    # Model always says (0.85, 0.10, 0.05); true H rate = 0.50
    true_probs = [0.50, 0.30, 0.20]
    outcome_choices: list[Outcome] = ["H", "D", "A"]
    actuals: list[Outcome] = [
        outcome_choices[i]
        for i in rng.choice(3, size=n, p=true_probs)
    ]
    preds = [_make_pred(0.85, 0.10, 0.05)] * n

    cal = IsotonicCalibrator().fit(preds, actuals)
    assert cal.fitted

    out = cal.apply(_make_pred(0.85, 0.10, 0.05))
    assert out.p_home < 0.85, (
        f"Calibrated p_home ({out.p_home:.4f}) should be pulled below 0.85 "
        f"toward the true H frequency of ~0.50"
    )


# ---------------------------------------------------------------------------
# 5. Existing temperature Calibrator still works
# ---------------------------------------------------------------------------

def test_existing_calibrator_still_works() -> None:
    rng = np.random.default_rng(42)
    n = 60
    outcome_choices: list[Outcome] = ["H", "D", "A"]
    preds: list[Prediction] = []
    actuals: list[Outcome] = []
    for _ in range(n):
        r = rng.dirichlet([3, 1, 1])
        preds.append(Prediction(float(r[0]), float(r[1]), float(r[2])))
        actuals.append(outcome_choices[rng.integers(3)])

    cal = Calibrator().fit(preds, actuals)
    assert cal.fitted, "Calibrator should fit with 60 samples"
    assert 0.1 <= cal._T <= 10.0, f"Temperature should be in bounds, got {cal._T}"

    probe = _make_pred(0.5, 0.3, 0.2)
    out = cal.apply(probe)
    total = out.p_home + out.p_draw + out.p_away
    assert abs(total - 1.0) < 1e-6, f"Output must sum to 1.0, got {total}"

    # Below-threshold case: should return identity
    small_cal = Calibrator().fit(preds[:10], actuals[:10])
    assert not small_cal.fitted
    assert small_cal.apply(probe) is probe
