# wc_oracle/ratings/history.py
"""Elo rating history tracker — chronological snapshots per team."""
from __future__ import annotations
import pandas as pd
from wc_oracle.ratings.elo import EloEngine, k_factor, goal_multiplier, expected_score
from wc_oracle.data.worldcup import host_advantage_flag


def elo_history(
    df: pd.DataFrame,
    teams: set[str] | None = None,
) -> dict[str, list[dict]]:
    """
    Run Elo chronologically over df and record rating snapshots after each match.

    After each match, append a snapshot {"date": iso_string, "rating": float}
    for BOTH teams involved (home and away).

    If `teams` is provided, restrict the returned dict to only those teams,
    but still process ALL matches for correct rating computation.

    Returns:
        dict mapping team_name -> list of {"date": str, "rating": float} in chronological order
    """
    eng = EloEngine()
    history: dict[str, list[dict]] = {}

    for row in df.itertuples(index=False):
        home = str(row.home_team)
        away = str(row.away_team)
        hg = int(row.home_score)
        ag = int(row.away_score)
        tournament = str(row.tournament)
        neutral = bool(getattr(row, "neutral", False))
        date_val = row.date  # already date object or can be str

        host_home = host_advantage_flag(home, neutral)

        # Use exact same update logic as EloEngine.update / fit_elo
        we = eng.expected(home, away, host_home)
        w = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        k = k_factor(tournament) * goal_multiplier(hg, ag)
        delta = k * (w - we)
        eng._r[home] = eng.rating(home) + delta
        eng._r[away] = eng.rating(away) - delta

        # Convert date to ISO string
        if hasattr(date_val, "isoformat"):
            date_str = date_val.isoformat()
        else:
            date_str = str(date_val)

        # Append snapshots for both teams
        for team in (home, away):
            if team not in history:
                history[team] = []
            history[team].append({"date": date_str, "rating": eng.rating(team)})

    if teams is not None:
        return {t: history.get(t, []) for t in teams}
    return history


def latest_ratings(df: pd.DataFrame) -> dict[str, float]:
    """Return final Elo rating per team after processing all matches."""
    eng = EloEngine()
    for row in df.itertuples(index=False):
        host_home = host_advantage_flag(
            str(row.home_team), bool(getattr(row, "neutral", False))
        )
        eng.update(
            str(row.home_team),
            str(row.away_team),
            int(row.home_score),
            int(row.away_score),
            str(row.tournament),
            host_home,
        )
    return dict(eng._r)
