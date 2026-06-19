from __future__ import annotations
import pandas as pd
from wc_oracle.data.worldcup import host_advantage_flag

def expected_score(rating_home: float, rating_away: float, home_adv: float = 100.0) -> float:
    dr = (rating_home + home_adv) - rating_away
    return 1.0 / (10 ** (-dr / 400.0) + 1.0)

def k_factor(tournament: str) -> float:
    t = (tournament or "").lower()
    if "world cup" in t and "qualif" not in t:
        return 60.0
    if any(x in t for x in ["copa am", "euro", "african cup", "confederations", "asian cup", "gold cup"]) and "qualif" not in t:
        return 50.0
    if "qualif" in t or "nations league" in t:
        return 40.0
    if "friendly" in t:
        return 20.0
    return 30.0

def goal_multiplier(home_goals: int, away_goals: int) -> float:
    n = abs(home_goals - away_goals)
    if n <= 1:
        return 1.0
    if n == 2:
        return 1.5
    if n == 3:
        return 1.75
    return (11 + n) / 8.0

class EloEngine:
    def __init__(self, base: float = 1500.0, home_adv: float = 100.0):
        self.base = base
        self.home_adv = home_adv
        self._r: dict[str, float] = {}

    def rating(self, team: str) -> float:
        return self._r.get(team, self.base)

    def expected(self, home: str, away: str, host_home: bool) -> float:
        adv = self.home_adv if host_home else 0.0
        return expected_score(self.rating(home), self.rating(away), home_adv=adv)

    def update(self, home, away, hg, ag, tournament, host_home: bool) -> None:
        we = self.expected(home, away, host_home)
        w = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        k = k_factor(tournament) * goal_multiplier(hg, ag)
        delta = k * (w - we)
        self._r[home] = self.rating(home) + delta
        self._r[away] = self.rating(away) - delta

def fit_elo(df: pd.DataFrame) -> EloEngine:
    eng = EloEngine()
    for row in df.itertuples(index=False):
        host_home = host_advantage_flag(row.home_team, bool(getattr(row, "neutral", False)))
        eng.update(row.home_team, row.away_team, int(row.home_score),
                   int(row.away_score), str(row.tournament), host_home)
    return eng
