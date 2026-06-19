from __future__ import annotations
from wc_oracle.types import Prediction
from wc_oracle.ratings.elo import EloEngine
from wc_oracle.models.dixon_coles import DixonColesModel

def elo_to_prediction(expected_home: float, draw_share: float = 0.27) -> Prediction:
    rest = 1.0 - draw_share
    return Prediction(rest * expected_home, draw_share, rest * (1.0 - expected_home))

def blend(elo_pred: Prediction, dc_pred: Prediction, w_dc: float = 0.6) -> Prediction:
    we = 1.0 - w_dc
    h = we * elo_pred.p_home + w_dc * dc_pred.p_home
    d = we * elo_pred.p_draw + w_dc * dc_pred.p_draw
    a = we * elo_pred.p_away + w_dc * dc_pred.p_away
    s = h + d + a
    return Prediction(h / s, d / s, a / s)

class HybridPredictor:
    def __init__(self, elo: EloEngine, dc: DixonColesModel, w_dc: float = 0.6):
        self.elo = elo
        self.dc = dc
        self.w_dc = w_dc

    def predict(self, home: str, away: str, host_home: bool) -> Prediction:
        elo_pred = elo_to_prediction(self.elo.expected(home, away, host_home))
        try:
            dc_pred = self.dc.predict(home, away)
        except (KeyError, RuntimeError):
            return elo_pred
        return blend(elo_pred, dc_pred, w_dc=self.w_dc)
