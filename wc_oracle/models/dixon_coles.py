"""Time-weighted Dixon-Coles bivariate-Poisson goal model.

The plan's first choice is to wrap ``penaltyblog.models.DixonColesGoalModel``.
The penaltyblog API was confirmed to be:

    DixonColesGoalModel(goals_home, goals_away, teams_home, teams_away, weights=...)
    model.fit()
    grid = model.predict(home, away)   # -> FootballProbabilityGrid
    grid.home_win / grid.draw / grid.away_win

However, on small / sparse samples penaltyblog's optimiser frequently
returns a degenerate solution whose score grid contains negative
probabilities, raising ``ValueError: goal_matrix contains negative
probabilities`` (reproduced on the synthetic fixture and observed on
sparse real-data slices during walk-forward).

Per the approved plan's escape hatch, we therefore ship a self-contained
Dixon-Coles implementation (independent Poisson with attack/defence/home
parameters fitted by weighted MLE via scipy, plus the classic low-score
tau correction). It exposes the *identical* public interface
(``time_weights`` + ``DixonColesModel.fit/.predict``) and is numerically
robust because probabilities are built from exp(lambda) Poisson pmfs that
are non-negative by construction.
"""
from __future__ import annotations
from datetime import date
from typing import Sequence
import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from wc_oracle.types import Prediction


def time_weights(dates: Sequence[date], as_of: date, xi: float = 0.0019) -> np.ndarray:
    """Exponential time-decay weights: more recent matches weigh more."""
    out = np.empty(len(dates), dtype=float)
    for i, d in enumerate(dates):
        days_before = (as_of - d).days
        out[i] = np.exp(-xi * days_before) if days_before >= 0 else 0.0
    return out


def _tau(x: int, y: int, lam: float, mu: float, rho: float) -> float:
    """Dixon-Coles low-score dependency correction."""
    if x == 0 and y == 0:
        return 1.0 - lam * mu * rho
    if x == 0 and y == 1:
        return 1.0 + lam * rho
    if x == 1 and y == 0:
        return 1.0 + mu * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


class DixonColesModel:
    """Self-contained, robust Dixon-Coles model with a penaltyblog-compatible API."""

    def __init__(self, max_goals: int = 10) -> None:
        self._fitted = False
        self.max_goals = max_goals
        self.teams: list[str] = []
        self._attack: dict[str, float] = {}
        self._defence: dict[str, float] = {}
        self.home_adv: float = 0.0
        self.rho: float = 0.0

    def fit(self, df: pd.DataFrame, as_of: date, xi: float = 0.0019,
            minimizer_options: dict | None = None) -> "DixonColesModel":
        train = df[df["date"] < as_of].copy()
        if train.empty:
            raise ValueError("no training rows before as_of")

        weights = time_weights(list(train["date"]), as_of=as_of, xi=xi)
        hg = train["home_score"].to_numpy(dtype=int)
        ag = train["away_score"].to_numpy(dtype=int)
        home = train["home_team"].to_numpy(dtype=object)
        away = train["away_team"].to_numpy(dtype=object)

        teams = sorted(set(home.tolist()) | set(away.tolist()))
        self.teams = teams
        n = len(teams)
        idx = {t: i for i, t in enumerate(teams)}

        # Parameter vector: [attack(n), defence(n), home_adv, rho]
        # attack[0] is pinned by a sum-to-zero constraint applied in unpack.
        def unpack(p: np.ndarray):
            atk = np.empty(n)
            atk[1:] = p[: n - 1]
            atk[0] = -atk[1:].sum()  # identifiability: attacks sum to zero
            dfn = p[n - 1 : 2 * n - 1]
            ha = p[2 * n - 1]
            rho = p[2 * n]
            return atk, dfn, ha, rho

        hi = np.array([idx[t] for t in home])
        ai = np.array([idx[t] for t in away])

        def neg_log_like(p: np.ndarray) -> float:
            atk, dfn, ha, rho = unpack(p)
            lam = np.exp(atk[hi] + dfn[ai] + ha)
            mu = np.exp(atk[ai] + dfn[hi])
            lam = np.clip(lam, 1e-8, 30.0)
            mu = np.clip(mu, 1e-8, 30.0)
            # Poisson log-pmf
            ll = (hg * np.log(lam) - lam - _gammaln_arr(hg)
                  + ag * np.log(mu) - mu - _gammaln_arr(ag))
            # tau correction (vectorised over the four low-score cells)
            tau = np.ones_like(lam)
            m00 = (hg == 0) & (ag == 0)
            m01 = (hg == 0) & (ag == 1)
            m10 = (hg == 1) & (ag == 0)
            m11 = (hg == 1) & (ag == 1)
            tau[m00] = 1.0 - lam[m00] * mu[m00] * rho
            tau[m01] = 1.0 + lam[m01] * rho
            tau[m10] = 1.0 + mu[m10] * rho
            tau[m11] = 1.0 - rho
            tau = np.clip(tau, 1e-10, None)
            ll = ll + np.log(tau)
            return -float(np.sum(weights * ll))

        x0 = np.concatenate([
            np.zeros(n - 1),        # attack (free params)
            np.zeros(n),            # defence
            np.array([0.25]),       # home advantage
            np.array([0.0]),        # rho
        ])
        bounds = ([(-3, 3)] * (n - 1) + [(-3, 3)] * n
                  + [(-1.0, 1.5)] + [(-0.2, 0.2)])
        res = minimize(neg_log_like, x0, method="L-BFGS-B", bounds=bounds,
                       options=minimizer_options)

        atk, dfn, ha, rho = unpack(res.x)
        self._attack = {t: float(atk[i]) for t, i in idx.items()}
        self._defence = {t: float(dfn[i]) for t, i in idx.items()}
        self.home_adv = float(ha)
        self.rho = float(rho)
        self._fitted = True
        return self

    def _lambdas(self, home: str, away: str) -> tuple[float, float]:
        ah = self._attack[home]
        dh = self._defence[home]
        aa = self._attack[away]
        da = self._defence[away]
        lam = math.exp(ah + da + self.home_adv)
        mu = math.exp(aa + dh)
        return min(lam, 30.0), min(mu, 30.0)

    def predict(self, home: str, away: str) -> Prediction:
        if not self._fitted:
            raise RuntimeError("model not fitted")
        if home not in self._attack or away not in self._attack:
            raise KeyError(f"unknown team(s): {home!r}, {away!r}")

        lam, mu = self._lambdas(home, away)
        mg = self.max_goals
        # Poisson pmf vectors
        i = np.arange(mg + 1)
        log_fact = np.array([math.lgamma(k + 1) for k in i])
        ph = np.exp(i * math.log(lam) - lam - log_fact)
        pa = np.exp(i * math.log(mu) - mu - log_fact)
        grid = np.outer(ph, pa)  # [home_goals, away_goals]

        # Apply tau correction to the four low-score cells.
        grid[0, 0] *= 1.0 - lam * mu * self.rho
        grid[0, 1] *= 1.0 + lam * self.rho
        grid[1, 0] *= 1.0 + mu * self.rho
        grid[1, 1] *= 1.0 - self.rho
        grid = np.clip(grid, 0.0, None)

        total = grid.sum()
        if total <= 0:
            raise RuntimeError("degenerate probability grid")
        grid = grid / total

        p_home = float(np.tril(grid, -1).sum())   # home goals > away goals
        p_away = float(np.triu(grid, 1).sum())    # away goals > home goals
        p_draw = float(np.trace(grid))
        s = p_home + p_draw + p_away
        return Prediction(p_home / s, p_draw / s, p_away / s)


def _gammaln_arr(arr: np.ndarray) -> np.ndarray:
    return np.array([math.lgamma(int(k) + 1) for k in arr], dtype=float)
