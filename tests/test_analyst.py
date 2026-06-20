from wc_oracle.types import Prediction
from wc_oracle.analyst.adjuster import (
    Adjustment, apply_adjustment, build_analyst_prompt, parse_adjustment,
)


def test_apply_adjustment_tilts_and_renormalizes():
    base = Prediction(0.50, 0.30, 0.20)
    adj = Adjustment(delta_home=-0.10, delta_draw=0.0, delta_away=0.10)
    out = apply_adjustment(base, adj)
    assert abs(sum(out.as_tuple()) - 1.0) < 1e-9
    assert out.p_home < base.p_home and out.p_away > base.p_away


def test_apply_adjustment_clamps_extreme_deltas():
    base = Prediction(0.50, 0.30, 0.20)
    wild = Adjustment(delta_home=5.0, delta_draw=-5.0, delta_away=0.0)
    out = apply_adjustment(base, wild, max_shift=0.10)
    assert abs(sum(out.as_tuple()) - 1.0) < 1e-9
    assert out.p_home < 0.62
    assert out.argmax() == "H"


def test_zero_adjustment_is_identity_after_normalization():
    base = Prediction(0.45, 0.30, 0.25)
    out = apply_adjustment(base, Adjustment(0.0, 0.0, 0.0))
    assert abs(out.p_home - 0.45) < 1e-9


def test_parse_adjustment_tolerates_fenced_json():
    text = 'Here is my call:\n```json\n{"rationale":"star striker out","delta_home":-0.08,' \
           '"delta_draw":0.03,"delta_away":0.05,"confidence":0.6}\n```'
    adj = parse_adjustment(text)
    assert adj.delta_home == -0.08 and adj.confidence == 0.6
    assert "striker" in adj.rationale


def test_prompt_anchors_on_base():
    p = build_analyst_prompt("Spain", "France", Prediction(0.46, 0.27, 0.27), "key defender suspended")
    assert "Spain" in p and "France" in p
    assert "46%" in p
    assert "key defender suspended" in p
