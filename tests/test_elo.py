from wc_oracle.ratings.elo import expected_score, k_factor, goal_multiplier, fit_elo

def test_expected_score_symmetry_and_home_adv():
    assert abs(expected_score(1500, 1500, home_adv=0.0) - 0.5) < 1e-9
    assert expected_score(1500, 1500, home_adv=100.0) > 0.5

def test_k_factor_and_goal_multiplier():
    assert k_factor("FIFA World Cup") == 60
    assert k_factor("Friendly") == 20
    assert goal_multiplier(1, 0) == 1.0
    assert goal_multiplier(3, 1) == 1.5
    assert goal_multiplier(5, 0) == (11 + 5) / 8

def test_engine_updates(synth_history):
    eng = fit_elo(synth_history)
    assert eng.rating("A") > eng.rating("B")
    assert eng.rating("A") > eng.rating("C")
    assert 0.5 < eng.expected("A", "B", host_home=False) < 1.0
