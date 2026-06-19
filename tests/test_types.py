import pytest
from wc_oracle.types import outcome_from_goals, Prediction

def test_outcome_from_goals():
    assert outcome_from_goals(2, 0) == "H"
    assert outcome_from_goals(1, 1) == "D"
    assert outcome_from_goals(0, 3) == "A"

def test_prediction_argmax_and_sum_validation():
    p = Prediction(0.5, 0.3, 0.2)
    assert p.argmax() == "H"
    assert p.as_tuple() == (0.5, 0.3, 0.2)

def test_prediction_rejects_non_normalized():
    with pytest.raises(ValueError):
        Prediction(0.5, 0.5, 0.5)
