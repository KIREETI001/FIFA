from wc_oracle.types import Prediction
from wc_oracle.betting.value import (
    implied_prob, overround, devig_multiplicative, expected_value,
    kelly_fraction, stake_fraction, clv, find_value_bets,
)


def test_implied_and_overround():
    assert abs(implied_prob(2.0) - 0.5) < 1e-9
    assert abs(overround([2.0, 4.0, 4.0])) < 1e-9
    assert overround([1.9, 3.6, 3.8]) > 0


def test_devig_sums_to_one():
    fair = devig_multiplicative([1.9, 3.6, 3.8])
    assert abs(sum(fair) - 1.0) < 1e-9
    assert all(0 < p < 1 for p in fair)


def test_expected_value_and_kelly():
    assert abs(expected_value(0.6, 2.0) - 0.2) < 1e-9
    assert abs(kelly_fraction(0.6, 2.0) - 0.2) < 1e-9
    assert kelly_fraction(0.4, 2.0) == 0.0


def test_stake_fraction_capped_and_fractional():
    assert abs(stake_fraction(0.6, 2.0, k=0.25, cap=0.02) - 0.02) < 1e-9
    assert abs(stake_fraction(0.6, 2.0, k=0.25, cap=1.0) - 0.05) < 1e-9


def test_clv():
    assert abs(clv(2.10, 2.00) - 0.05) < 1e-9
    assert clv(1.95, 2.00) < 0


def test_find_value_bets_flags_only_real_edges():
    model = Prediction(0.60, 0.25, 0.15)
    odds = {"H": 2.10, "D": 3.5, "A": 6.0}
    bets = find_value_bets(model, odds, min_ev=0.02)
    outcomes = {b.outcome for b in bets}
    assert "H" in outcomes
    h = next(b for b in bets if b.outcome == "H")
    assert h.ev > 0 and h.model_prob > h.fair_prob and 0 < h.stake_fraction <= 0.02


def test_find_value_bets_empty_when_no_edge():
    model = Prediction(0.50, 0.27, 0.23)
    odds = {"H": 2.0, "D": 3.7, "A": 4.3}
    assert find_value_bets(model, odds, min_ev=0.02) == []
