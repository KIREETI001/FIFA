from __future__ import annotations
import pandas as pd
from datetime import date
from wc_oracle.types import Prediction, Outcome, outcome_from_goals
from wc_oracle.ratings.elo import fit_elo
from wc_oracle.models.dixon_coles import DixonColesModel
from wc_oracle.models.blend import HybridPredictor, blend, elo_to_prediction
from wc_oracle.models.refiner import XGBRefiner, NotFittedEnoughError
from wc_oracle.features.assemble import assemble_features, features_to_vector
from wc_oracle.data.worldcup import host_advantage_flag


def build_refiner_ensemble(
    history: pd.DataFrame,
    as_of: date,
    *,
    w_dc: float = 0.6,
    xi: float = 0.0019,
    minimizer_options: dict | None = None,
):
    """Build a predictor callable from history, using only date < as_of data.

    Returns a callable (home, away, host_home) -> Prediction.
    Falls back to plain blend if not enough training data for XGBRefiner.
    """
    train = history[history["date"] < as_of]

    # Fit Elo on strict prior data
    elo = fit_elo(train)

    # Fit DC
    try:
        dc = DixonColesModel().fit(history, as_of=as_of, xi=xi,
                                   minimizer_options=minimizer_options)
    except (ValueError, RuntimeError, KeyError):
        dc = DixonColesModel()

    hybrid = HybridPredictor(elo, dc, w_dc=w_dc)

    # Assemble features + labels for all training matches (leak-free)
    X: list[list[float]] = []
    y: list[Outcome] = []

    for row in train.itertuples(index=False):
        match_date = row.date
        prior = history[history["date"] < match_date]
        if prior.empty:
            continue
        row_elo = fit_elo(prior)
        try:
            row_dc = DixonColesModel().fit(prior, as_of=match_date, xi=xi,
                                           minimizer_options=minimizer_options)
        except (ValueError, RuntimeError, KeyError):
            row_dc = DixonColesModel()

        hh = host_advantage_flag(row.home_team, bool(getattr(row, "neutral", False)))
        try:
            feats = assemble_features(
                row_elo, row_dc, prior,
                row.home_team, row.away_team, match_date, hh,
            )
        except Exception:
            continue

        outcome: Outcome = outcome_from_goals(int(row.home_score), int(row.away_score))
        X.append(features_to_vector(feats))
        y.append(outcome)

    # Try to fit XGBRefiner; fall back to blend if not enough data
    refiner = None
    try:
        refiner = XGBRefiner().fit(X, y)
    except NotFittedEnoughError:
        pass

    def predict(home: str, away: str, host_home: bool) -> Prediction:
        blend_pred = hybrid.predict(home, away, host_home)
        if refiner is None:
            return blend_pred
        try:
            feats = assemble_features(elo, dc, train, home, away, as_of, host_home)
            xgb_pred = refiner.predict_one(features_to_vector(feats))
            # Blend refiner (0.5) with DC hybrid (0.5)
            h = 0.5 * xgb_pred.p_home + 0.5 * blend_pred.p_home
            d = 0.5 * xgb_pred.p_draw + 0.5 * blend_pred.p_draw
            a = 0.5 * xgb_pred.p_away + 0.5 * blend_pred.p_away
            s = h + d + a
            return Prediction(h / s, d / s, a / s)
        except Exception:
            return blend_pred

    return predict
