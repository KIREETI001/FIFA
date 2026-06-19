from wc_oracle.types import Prediction
from wc_oracle.eval.metrics import rps, brier, log_loss_outcome, summarize

def test_rps_ordinal_property():
    assert abs(rps(Prediction(0,0,1), "A") - 0.0) < 1e-9
    assert abs(rps(Prediction(0,1,0), "A") - 0.5) < 1e-9
    assert abs(rps(Prediction(1,0,0), "A") - 1.0) < 1e-9

def test_brier_and_logloss_perfect():
    p = Prediction(1.0, 0.0, 0.0)
    assert abs(brier(p, "H")) < 1e-9
    assert log_loss_outcome(p, "H") < 1e-9

def test_summarize_means():
    s = summarize([Prediction(0.6,0.3,0.1), Prediction(0.2,0.2,0.6)], ["H","A"])
    assert s["n"] == 2 and s["accuracy"] == 1.0
    assert 0.0 <= s["rps"] <= 1.0
