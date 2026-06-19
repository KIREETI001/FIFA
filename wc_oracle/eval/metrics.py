from __future__ import annotations
import math
from wc_oracle.types import Prediction, Outcome

_IDX = {"H": 0, "D": 1, "A": 2}

def _onehot(actual: Outcome):
    v = [0.0, 0.0, 0.0]
    v[_IDX[actual]] = 1.0
    return v

def rps(pred: Prediction, actual: Outcome) -> float:
    p = pred.as_tuple()
    e = _onehot(actual)
    cum_p = cum_e = total = 0.0
    for i in range(2):
        cum_p += p[i]; cum_e += e[i]
        total += (cum_p - cum_e) ** 2
    return total / 2.0

def brier(pred: Prediction, actual: Outcome) -> float:
    p = pred.as_tuple(); e = _onehot(actual)
    return sum((p[i] - e[i]) ** 2 for i in range(3))

def log_loss_outcome(pred: Prediction, actual: Outcome, eps: float = 1e-15) -> float:
    p = pred.as_tuple()[_IDX[actual]]
    return -math.log(min(max(p, eps), 1.0))

def summarize(preds, actuals) -> dict:
    n = len(preds)
    if n == 0:
        return {"rps": 0.0, "brier": 0.0, "log_loss": 0.0, "accuracy": 0.0, "n": 0}
    correct = sum(1 for p, a in zip(preds, actuals) if p.argmax() == a)
    return {
        "rps": sum(rps(p, a) for p, a in zip(preds, actuals)) / n,
        "brier": sum(brier(p, a) for p, a in zip(preds, actuals)) / n,
        "log_loss": sum(log_loss_outcome(p, a) for p, a in zip(preds, actuals)) / n,
        "accuracy": correct / n,
        "n": n,
    }
