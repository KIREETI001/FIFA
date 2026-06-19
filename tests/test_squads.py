from datetime import date
from wc_oracle.data.squads import load_squad_values
from wc_oracle.features.assemble import assemble_features, FEATURE_KEYS
from wc_oracle.ratings.elo import fit_elo
from wc_oracle.models.dixon_coles import DixonColesModel


def test_load_squad_values_returns_dict():
    result = load_squad_values()
    assert isinstance(result, dict)


def test_value_ratio_with_known_values(synth_history):
    as_of = date(2025, 2, 15)
    elo = fit_elo(synth_history[synth_history["date"] < as_of])
    dc = DixonColesModel().fit(synth_history, as_of=as_of)
    squad_values = {"A": 1000.0, "B": 500.0}
    feats = assemble_features(
        elo, dc, synth_history, "A", "B", as_of, False,
        squad_values=squad_values,
    )
    # A=1000, B=500 → ratio = 1000/1500 ≈ 0.667
    assert abs(feats["value_ratio"] - 1000.0 / 1500.0) < 1e-6


def test_value_ratio_defaults_to_half_when_missing(synth_history):
    as_of = date(2025, 2, 15)
    elo = fit_elo(synth_history[synth_history["date"] < as_of])
    dc = DixonColesModel().fit(synth_history, as_of=as_of)
    feats = assemble_features(elo, dc, synth_history, "A", "B", as_of, False)
    assert feats["value_ratio"] == 0.5


def test_value_ratio_in_feature_keys():
    assert "value_ratio" in FEATURE_KEYS
