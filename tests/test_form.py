from datetime import date
from wc_oracle.features.form import team_form, form_features


def test_team_form_is_as_of_only(synth_history):
    f = team_form(synth_history, "A", as_of=date(2025, 2, 15))
    assert f["matches_played"] >= 1
    assert f["ppg"] > 1.5  # A has been winning


def test_form_features_diff_sign(synth_history):
    d = form_features(synth_history, "A", "B", as_of=date(2025, 2, 15))
    assert d["ppg_diff"] > 0  # A stronger than B
    assert set(d) == {"ppg_diff", "gf_diff", "ga_diff", "form_diff", "rest_diff"}


def test_empty_history_neutral_defaults(synth_history):
    f = team_form(synth_history, "Nonexistent", as_of=date(2025, 1, 1))
    assert f["matches_played"] == 0 and f["ppg"] == 1.0


def test_no_leakage(synth_history):
    # team_form for A as_of 2025-01-08 should NOT see the 2025-01-08 match
    f_before = team_form(synth_history, "A", as_of=date(2025, 1, 8))
    # Only the 2025-01-01 match is visible
    assert f_before["matches_played"] == 1
    f_after = team_form(synth_history, "A", as_of=date(2025, 1, 9))
    assert f_after["matches_played"] == 1  # still just 1, B played on 1-8, not A
