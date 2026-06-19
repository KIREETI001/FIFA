from __future__ import annotations
import numpy as np
from wc_oracle.types import Prediction, Outcome

_OUTCOME_TO_INT: dict[Outcome, int] = {"H": 0, "D": 1, "A": 2}
_INT_TO_OUTCOME: dict[int, Outcome] = {0: "H", 1: "D", 2: "A"}


class NotFittedEnoughError(Exception):
    pass


class XGBRefiner:
    """XGBoost multi-class softprob refiner over stacked features."""

    def __init__(self) -> None:
        self._model = None

    def fit(self, X: list[list[float]], y: list[Outcome]) -> "XGBRefiner":
        if len(X) < 50:
            raise NotFittedEnoughError(
                f"Need at least 50 samples, got {len(X)}"
            )
        y_int = [_OUTCOME_TO_INT[o] for o in y]
        if len(set(y_int)) < 2:
            raise NotFittedEnoughError("Need at least 2 classes present in training data")

        try:
            from xgboost import XGBClassifier
        except ImportError as e:
            raise ImportError("xgboost>=2.0 is required for XGBRefiner") from e

        self._model = XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            max_depth=3,
            n_estimators=300,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            min_child_weight=5,
            eval_metric="mlogloss",
            verbosity=0,
        )
        self._model.fit(np.array(X, dtype=float), np.array(y_int, dtype=int))
        return self

    def predict_one(self, x: list[float]) -> Prediction:
        if self._model is None:
            raise RuntimeError("XGBRefiner has not been fitted")
        proba = self._model.predict_proba(np.array([x], dtype=float))[0]
        # proba is [p_H, p_D, p_A] — softprob already normalized
        s = float(proba.sum())
        p_home = float(proba[0]) / s
        p_draw = float(proba[1]) / s
        p_away = float(proba[2]) / s
        return Prediction(p_home, p_draw, p_away)
