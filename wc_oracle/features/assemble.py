from __future__ import annotations
import pandas as pd
from datetime import date
from wc_oracle.ratings.elo import EloEngine
from wc_oracle.models.dixon_coles import DixonColesModel
from wc_oracle.models.blend import elo_to_prediction
from wc_oracle.features.form import form_features

# Stable ordered list of all feature names
FEATURE_KEYS: list[str] = [
    "elo_diff",
    "elo_expected",
    "dc_p_home",
    "dc_p_draw",
    "dc_p_away",
    "ppg_diff",
    "gf_diff",
    "ga_diff",
    "form_diff",
    "rest_diff",
    "host_home",
    "value_ratio",
]


def assemble_features(
    elo: EloEngine,
    dc: DixonColesModel,
    history: pd.DataFrame,
    home: str,
    away: str,
    as_of: date,
    host_home: bool,
    squad_values: dict[str, float] | None = None,
) -> dict[str, float]:
    """Assemble all features for a match. Uses only data from before as_of."""
    # Elo features
    elo_home = elo.rating(home)
    elo_away = elo.rating(away)
    elo_diff = elo_home - elo_away
    elo_expected = elo.expected(home, away, host_home)

    # DC features with Elo fallback
    try:
        dc_pred = dc.predict(home, away)
        dc_p_home = float(dc_pred.p_home)
        dc_p_draw = float(dc_pred.p_draw)
        dc_p_away = float(dc_pred.p_away)
    except (KeyError, RuntimeError):
        fallback = elo_to_prediction(elo_expected)
        dc_p_home = float(fallback.p_home)
        dc_p_draw = float(fallback.p_draw)
        dc_p_away = float(fallback.p_away)

    # Form features
    ff = form_features(history, home, away, as_of)

    # Squad value ratio: home / (home + away), defaults to 0.5 when unavailable
    if squad_values and home in squad_values and away in squad_values:
        v_home = squad_values[home]
        v_away = squad_values[away]
        total = v_home + v_away
        value_ratio = float(v_home / total) if total > 0 else 0.5
    else:
        value_ratio = 0.5

    return {
        "elo_diff": float(elo_diff),
        "elo_expected": float(elo_expected),
        "dc_p_home": dc_p_home,
        "dc_p_draw": dc_p_draw,
        "dc_p_away": dc_p_away,
        "ppg_diff": float(ff["ppg_diff"]),
        "gf_diff": float(ff["gf_diff"]),
        "ga_diff": float(ff["ga_diff"]),
        "form_diff": float(ff["form_diff"]),
        "rest_diff": float(ff["rest_diff"]),
        "host_home": float(host_home),
        "value_ratio": value_ratio,
    }


def features_to_vector(feats: dict) -> list[float]:
    """Return feature values in FEATURE_KEYS order."""
    return [feats[k] for k in FEATURE_KEYS]
