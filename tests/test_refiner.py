import pytest
from wc_oracle.models.refiner import XGBRefiner, NotFittedEnoughError
from wc_oracle.types import Prediction


def _make_data(n: int, outcomes=None):
    """Generate n fake feature vectors and outcomes."""
    import random
    random.seed(42)
    X = [[random.gauss(0, 1) for _ in range(12)] for _ in range(n)]
    if outcomes is None:
        cycle = ["H", "D", "A"]
        y = [cycle[i % 3] for i in range(n)]
    else:
        y = list(outcomes)
    return X, y


def test_not_fitted_enough_too_few():
    r = XGBRefiner()
    X, y = _make_data(30)
    with pytest.raises(NotFittedEnoughError):
        r.fit(X, y)


def test_not_fitted_enough_one_class():
    r = XGBRefiner()
    X, y = _make_data(60, outcomes=["H"] * 60)
    with pytest.raises(NotFittedEnoughError):
        r.fit(X, y)


def test_fit_and_predict():
    r = XGBRefiner()
    X, y = _make_data(120)
    r.fit(X, y)
    pred = r.predict_one(X[0])
    assert isinstance(pred, Prediction)
    assert abs(pred.p_home + pred.p_draw + pred.p_away - 1.0) < 1e-6
    assert pred.p_home >= 0 and pred.p_draw >= 0 and pred.p_away >= 0


def test_predict_not_fitted_raises():
    r = XGBRefiner()
    with pytest.raises(RuntimeError):
        r.predict_one([0.0] * 12)
