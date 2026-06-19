from datetime import date
from wc_oracle.types import Prediction
from wc_oracle.models.blend import elo_to_prediction, blend, HybridPredictor
from wc_oracle.ratings.elo import fit_elo
from wc_oracle.models.dixon_coles import DixonColesModel

def test_elo_to_prediction_normalizes_and_favours_higher():
    p = elo_to_prediction(0.7)
    assert abs(sum(p.as_tuple()) - 1.0) < 1e-6
    assert p.p_home > p.p_away

def test_blend_is_weighted_average():
    a = Prediction(0.6, 0.2, 0.2)
    b = Prediction(0.2, 0.2, 0.6)
    out = blend(a, b, w_dc=0.5)
    assert abs(out.p_home - 0.4) < 1e-6
    assert abs(sum(out.as_tuple()) - 1.0) < 1e-6

def test_hybrid_predictor_fallback_for_unknown(synth_history):
    elo = fit_elo(synth_history)
    dc = DixonColesModel().fit(synth_history, as_of=date(2025, 3, 1))
    hp = HybridPredictor(elo, dc)
    pred = hp.predict("A", "ZZZ_unknown", host_home=False)
    assert abs(sum(pred.as_tuple()) - 1.0) < 1e-6
