from __future__ import annotations
import math
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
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


class IsotonicCalibrator:
    """One-vs-rest isotonic regression calibrator for 3-class outcome probabilities."""

    fitted: bool = False

    def fit(self, preds: list[Prediction], actuals: list[Outcome]) -> "IsotonicCalibrator":
        if len(preds) < 30:
            self.fitted = False
            return self

        ph = np.array([p.p_home for p in preds])
        pd = np.array([p.p_draw for p in preds])
        pa = np.array([p.p_away for p in preds])

        yh = np.array([1.0 if o == "H" else 0.0 for o in actuals])
        yd = np.array([1.0 if o == "D" else 0.0 for o in actuals])
        ya = np.array([1.0 if o == "A" else 0.0 for o in actuals])

        self._iso_H = IsotonicRegression(out_of_bounds="clip").fit(ph, yh)
        self._iso_D = IsotonicRegression(out_of_bounds="clip").fit(pd, yd)
        self._iso_A = IsotonicRegression(out_of_bounds="clip").fit(pa, ya)

        self.fitted = True
        return self

    def apply(self, p: Prediction) -> Prediction:
        if not self.fitted:
            return p

        ph = float(self._iso_H.predict([p.p_home])[0])
        pd = float(self._iso_D.predict([p.p_draw])[0])
        pa = float(self._iso_A.predict([p.p_away])[0])

        # floor to avoid zeros
        ph = max(ph, 1e-9)
        pd = max(pd, 1e-9)
        pa = max(pa, 1e-9)

        total = ph + pd + pa
        return Prediction(ph / total, pd / total, pa / total)
