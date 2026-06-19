from datetime import date
from wc_oracle.features.assemble import assemble_features, features_to_vector, FEATURE_KEYS
from wc_oracle.ratings.elo import fit_elo
from wc_oracle.models.dixon_coles import DixonColesModel


def test_keys_and_types(synth_history):
    as_of = date(2025, 2, 15)
    elo = fit_elo(synth_history[synth_history["date"] < as_of])
    dc = DixonColesModel().fit(synth_history, as_of=as_of)
    feats = assemble_features(elo, dc, synth_history, "A", "B", as_of, host_home=False)
    assert set(feats.keys()) == set(FEATURE_KEYS)
    assert all(isinstance(v, float) for v in feats.values())


def test_dc_probs_sum_to_one(synth_history):
    as_of = date(2025, 2, 15)
    elo = fit_elo(synth_history[synth_history["date"] < as_of])
    dc = DixonColesModel().fit(synth_history, as_of=as_of)
    feats = assemble_features(elo, dc, synth_history, "A", "B", as_of, host_home=False)
    total = feats["dc_p_home"] + feats["dc_p_draw"] + feats["dc_p_away"]
    assert abs(total - 1.0) < 1e-6


def test_elo_diff_sign(synth_history):
    as_of = date(2025, 2, 15)
    elo = fit_elo(synth_history[synth_history["date"] < as_of])
    dc = DixonColesModel().fit(synth_history, as_of=as_of)
    feats = assemble_features(elo, dc, synth_history, "A", "B", as_of, host_home=False)
    assert feats["elo_diff"] > 0  # A is stronger than B


def test_features_to_vector_order(synth_history):
    as_of = date(2025, 2, 15)
    elo = fit_elo(synth_history[synth_history["date"] < as_of])
    dc = DixonColesModel().fit(synth_history, as_of=as_of)
    feats = assemble_features(elo, dc, synth_history, "A", "B", as_of, host_home=False)
    vec = features_to_vector(feats)
    assert len(vec) == len(FEATURE_KEYS)
    assert vec[FEATURE_KEYS.index("elo_diff")] == feats["elo_diff"]
