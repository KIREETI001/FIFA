from __future__ import annotations
import math
import numpy as np
from scipy.optimize import minimize_scalar
from wc_oracle.types import Prediction, Outcome

_OUTCOME_IDX: dict[Outcome, int] = {"H": 0, "D": 1, "A": 2}


class Calibrator:
    """Temperature-scaling calibrator for 3-class outcome probabilities."""

    fitted: bool = False
    _T: float = 1.0

    def fit(self, probs: list[Prediction], actuals: list[Outcome]) -> "Calibrator":
        if len(probs) < 30:
            self.fitted = False
            return self

        log_probs = np.array(
            [[math.log(max(p.p_home, 1e-15)),
              math.log(max(p.p_draw, 1e-15)),
              math.log(max(p.p_away, 1e-15))]
             for p in probs]
        )  # shape (N, 3)
        labels = np.array([_OUTCOME_IDX[o] for o in actuals])

        def neg_log_loss(T: float) -> float:
            if T <= 0:
                return 1e9
            scaled = log_probs / T
            # log-sum-exp for normalization
            mx = scaled.max(axis=1, keepdims=True)
            log_z = mx + np.log(np.exp(scaled - mx).sum(axis=1, keepdims=True))
            log_norm = scaled - log_z
            return -float(log_norm[np.arange(len(labels)), labels].mean())

        result = minimize_scalar(neg_log_loss, bounds=(0.1, 10.0), method="bounded")
        self._T = float(result.x)
        self.fitted = True
        return self

    def apply(self, p: Prediction) -> Prediction:
        if not self.fitted:
            return p
        log_p = np.array([
            math.log(max(p.p_home, 1e-15)),
            math.log(max(p.p_draw, 1e-15)),
            math.log(max(p.p_away, 1e-15)),
        ])
        scaled = log_p / self._T
        mx = scaled.max()
        exp_s = np.exp(scaled - mx)
        norm = exp_s / exp_s.sum()
        return Prediction(float(norm[0]), float(norm[1]), float(norm[2]))
