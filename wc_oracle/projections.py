"""Project match detail for upcoming (not-yet-played) WC2026 fixtures.

Given a fitted model and the most-recent real lineup for each team, produce a
match-detail dict in the same contract as :func:`~wc_oracle.data.match_detail.parse_summary`
plus a top-level ``"kind": "projected"`` field.

Public API
----------
    project_detail(home, away, model, latest_home_lineup, latest_away_lineup) -> dict
"""
from __future__ import annotations

import numpy as np

# Positions considered attacking / midfield (used for likely-scorer projection)
_ATTACK_POSITIONS = frozenset([
    "FW", "CF", "SS", "AM", "LW", "RW", "ST", "CAM",
])
_MID_POSITIONS = frozenset([
    "MF", "CM", "CDM", "LM", "RM",
])
_ATTACK_OR_MID = _ATTACK_POSITIONS | _MID_POSITIONS


def _top_attackers(players: list[dict], n: int = 2) -> list[dict]:
    """Pick up to *n* starters by position priority: forwards before midfielders."""
    starters = [p for p in players if p.get("starter", True)]
    if not starters:
        starters = list(players)  # fallback: all players

    # Split into forwards and mids
    forwards = [p for p in starters if p.get("pos", "").upper() in _ATTACK_POSITIONS]
    mids = [p for p in starters if p.get("pos", "").upper() in _MID_POSITIONS]
    ordered = forwards + mids

    return ordered[:n]


def project_detail(
    home: str,
    away: str,
    model: object,
    latest_home_lineup: dict,
    latest_away_lineup: dict,
) -> dict:
    """Return a *projected* match-detail dict for an upcoming fixture.

    Parameters
    ----------
    home, away:
        Team names (must be known to *model*).
    model:
        Fitted model exposing ``.scoreline_grid(home, away) -> np.ndarray``.
    latest_home_lineup:
        Dict with optional keys ``"formation"`` (str) and ``"players"`` (list of
        player dicts in the parse_summary lineup format).
    latest_away_lineup:
        Same structure for the away team.

    Returns
    -------
    Dict matching the parse_summary contract plus ``"kind": "projected"``.
    All values are best-effort estimates, not actuals.
    """
    # --- Scoreline probability grid ---
    try:
        grid = model.scoreline_grid(home, away)
    except Exception:
        # Fallback: 1-0 to home (grid with all mass on [1,0])
        grid = np.zeros((11, 11))
        grid[1, 0] = 1.0

    # --- FT: most-likely scoreline (argmax of grid) ---
    idx = int(np.argmax(grid))
    n_cols = grid.shape[1]
    ft_home = int(idx // n_cols)
    ft_away = int(idx % n_cols)

    # --- HT: ~45% of expected FT goals per side (standard heuristic) ---
    ht_home = int(round(ft_home * 0.45))
    ht_away = int(round(ft_away * 0.45))

    # --- Formations ---
    formation_home: str | None = latest_home_lineup.get("formation") or None
    formation_away: str | None = latest_away_lineup.get("formation") or None

    # --- Lineups: pass through the caller-supplied players ---
    home_players: list[dict] = list(latest_home_lineup.get("players") or [])
    away_players: list[dict] = list(latest_away_lineup.get("players") or [])
    lineups = {"home": home_players, "away": away_players}

    # --- Projected scorers: top attackers / mids from both sides ---
    scorers: list[dict] = []
    for side, players in [("home", home_players), ("away", away_players)]:
        for p in _top_attackers(players, n=2):
            scorers.append({
                "team": side,
                "player": p.get("name", ""),
                "minute": None,
            })

    return {
        "kind": "projected",
        "ht_home": ht_home,
        "ht_away": ht_away,
        "ft_home": ft_home,
        "ft_away": ft_away,
        "formation_home": formation_home,
        "formation_away": formation_away,
        "lineups": lineups,
        "scorers": scorers,
    }
