from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

Outcome = Literal["H", "D", "A"]

def outcome_from_goals(home_goals: int, away_goals: int) -> Outcome:
    if home_goals > away_goals:
        return "H"
    if home_goals < away_goals:
        return "A"
    return "D"

@dataclass(frozen=True)
class Prediction:
    p_home: float
    p_draw: float
    p_away: float

    def __post_init__(self) -> None:
        total = self.p_home + self.p_draw + self.p_away
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"probabilities must sum to 1.0, got {total}")

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.p_home, self.p_draw, self.p_away)

    def argmax(self) -> Outcome:
        order: tuple[Outcome, ...] = ("H", "D", "A")
        t = self.as_tuple()
        return order[max(range(3), key=lambda i: t[i])]
