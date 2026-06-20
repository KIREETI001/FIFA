"""Pure Dixon-Coles scoreline grid utilities.

Public API
----------
    dixon_coles_grid(lambda_home, lambda_away, rho, max_goals) -> np.ndarray
    wdl_from_grid(grid) -> tuple[float, float, float]
    top_scorelines(grid, n) -> list[tuple[int, int, float]]
"""
from __future__ import annotations

import math

import numpy as np


def dixon_coles_grid(
    lambda_home: float,
    lambda_away: float,
    rho: float = -0.05,
    max_goals: int = 10,
) -> np.ndarray:
    """Dixon-Coles joint scoreline probability matrix.

    Returns a ``(max_goals+1) x (max_goals+1)`` array where entry ``[i, j]``
    is the probability that the home team scores ``i`` and the away team
    scores ``j``.

    The matrix is:
        1. Independent Poisson marginals (outer product)
        2. Multiplied by the Dixon-Coles tau correction on the four
           low-score cells {(0,0), (0,1), (1,0), (1,1)}
        3. Clipped to ≥ 0
        4. Renormalised to sum exactly to 1

    Parameters
    ----------
    lambda_home:
        Expected home goals (> 0).
    lambda_away:
        Expected away goals (> 0).
    rho:
        Dixon-Coles dependency parameter (typically small and negative,
        e.g. -0.05).  The four tau corrections must remain ≥ 0; they are
        clipped before renormalisation so edge-case values do not crash.
    max_goals:
        Maximum goals to model for each side (inclusive).  The grid is
        square: (max_goals+1) x (max_goals+1).
    """
    if lambda_home <= 0 or lambda_away <= 0:
        raise ValueError(
            f"lambda_home and lambda_away must be positive, "
            f"got {lambda_home}, {lambda_away}"
        )

    size = max_goals + 1
    goals = np.arange(size)

    # --- Poisson log-PMFs (vectorised) ---
    log_fact = np.array([math.lgamma(k + 1) for k in goals])  # log k!

    log_ph = goals * math.log(lambda_home) - lambda_home - log_fact  # log P(H=i)
    log_pa = goals * math.log(lambda_away) - lambda_away - log_fact  # log P(A=j)

    ph = np.exp(log_ph)
    pa = np.exp(log_pa)

    # Outer product: grid[i,j] = P(H=i) * P(A=j)
    grid = np.outer(ph, pa)

    # --- Dixon-Coles tau correction on four low-score cells ---
    lh, la = lambda_home, lambda_away

    # (0,0): tau = 1 - lh * la * rho
    grid[0, 0] *= max(0.0, 1.0 - lh * la * rho)
    # (0,1): tau = 1 + lh * rho
    grid[0, 1] *= max(0.0, 1.0 + lh * rho)
    # (1,0): tau = 1 + la * rho
    grid[1, 0] *= max(0.0, 1.0 + la * rho)
    # (1,1): tau = 1 - rho
    grid[1, 1] *= max(0.0, 1.0 - rho)

    # Clip and renormalise
    grid = np.clip(grid, 0.0, None)
    total = grid.sum()
    if total <= 0.0:
        raise RuntimeError("dixon_coles_grid produced an all-zero matrix")
    grid /= total

    return grid


def wdl_from_grid(grid: np.ndarray) -> tuple[float, float, float]:
    """Compute (home_win, draw, away_win) probabilities from a scoreline grid.

    - Home win: cells where i > j  (lower triangle, k=-1)
    - Draw:     cells where i == j (main diagonal)
    - Away win: cells where i < j  (upper triangle, k=1)

    Parameters
    ----------
    grid:
        Square probability matrix as returned by ``dixon_coles_grid``.

    Returns
    -------
    (p_home_win, p_draw, p_away_win) – three non-negative floats summing to 1.
    """
    p_home = float(np.tril(grid, -1).sum())
    p_draw = float(np.trace(grid))
    p_away = float(np.triu(grid, 1).sum())
    return p_home, p_draw, p_away


def top_scorelines(
    grid: np.ndarray,
    n: int = 6,
) -> list[tuple[int, int, float]]:
    """Return the ``n`` most probable (home_goals, away_goals, probability) tuples.

    Results are sorted in descending order of probability.

    Parameters
    ----------
    grid:
        Square probability matrix as returned by ``dixon_coles_grid``.
    n:
        Number of scorelines to return.  Clamped to ``grid.size`` if larger.
    """
    n = min(n, grid.size)
    flat = grid.ravel()
    # Partial sort: get indices of top-n probabilities (descending)
    top_idx = np.argpartition(flat, -n)[-n:]
    top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
    size = grid.shape[1]
    result = []
    for idx in top_idx:
        i = int(idx // size)
        j = int(idx % size)
        result.append((i, j, float(flat[idx])))
    return result
