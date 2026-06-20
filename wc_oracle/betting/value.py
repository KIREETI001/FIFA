"""Betting / value layer (Phase 2 goal): turn calibrated model probabilities
and bookmaker odds into value bets, with safe staking and CLV tracking.

Rules (from research):
- Bet only when BOTH model_prob > de-vigged fair_prob AND expected value > threshold.
- Stake fractional Kelly (default quarter-Kelly), hard-capped (default 2% bankroll).
- Judge the system by Closing Line Value (CLV), not short-term ROI.

All odds are DECIMAL (e.g. 2.50). Outcomes use "H"/"D"/"A".
"""
from __future__ import annotations

from dataclasses import dataclass
from wc_oracle.types import Prediction, Outcome

_ORDER: tuple[Outcome, ...] = ("H", "D", "A")


def implied_prob(decimal_odds: float) -> float:
    """Raw implied probability (includes the bookmaker margin)."""
    return 1.0 / decimal_odds


def overround(odds: list[float]) -> float:
    """Bookmaker margin: sum of raw implied probs minus 1 (>0 for real markets)."""
    return sum(1.0 / o for o in odds) - 1.0


def devig_multiplicative(odds: list[float]) -> list[float]:
    """Fair (margin-free) probabilities, proportional normalization."""
    inv = [1.0 / o for o in odds]
    s = sum(inv)
    return [x / s for x in inv]


def expected_value(prob: float, decimal_odds: float) -> float:
    """EV of a 1-unit stake: prob*odds - 1. Positive = +EV."""
    return prob * decimal_odds - 1.0


def kelly_fraction(prob: float, decimal_odds: float) -> float:
    """Full-Kelly stake fraction (>=0); 0 if no edge."""
    b = decimal_odds - 1.0
    if b <= 0:
        return 0.0
    f = (b * prob - (1.0 - prob)) / b
    return max(0.0, f)


def stake_fraction(prob: float, decimal_odds: float, k: float = 0.25, cap: float = 0.02) -> float:
    """Fractional Kelly (default quarter-Kelly) hard-capped (default 2% bankroll)."""
    return min(cap, k * kelly_fraction(prob, decimal_odds))


def clv(entry_odds: float, closing_odds: float) -> float:
    """Closing Line Value: >0 means you beat the closing price. (entry/closing - 1)."""
    return entry_odds / closing_odds - 1.0


@dataclass(frozen=True)
class ValueBet:
    outcome: Outcome
    model_prob: float
    fair_prob: float
    odds: float
    edge: float            # model_prob - fair_prob
    ev: float              # expected value of a unit stake
    stake_fraction: float  # fraction of bankroll to wager


def find_value_bets(
    model: Prediction,
    odds: dict[str, float],
    *,
    min_ev: float = 0.02,
    k: float = 0.25,
    cap: float = 0.02,
) -> list[ValueBet]:
    """Return +value bets where model prob beats the fair line AND EV >= min_ev.

    `odds` maps {"H","D","A"} -> decimal odds.
    """
    decimals = [odds["H"], odds["D"], odds["A"]]
    fair = devig_multiplicative(decimals)
    model_probs = {"H": model.p_home, "D": model.p_draw, "A": model.p_away}

    bets: list[ValueBet] = []
    for i, oc in enumerate(_ORDER):
        mp = model_probs[oc]
        o = odds[oc]
        fp = fair[i]
        ev = expected_value(mp, o)
        if mp > fp and ev >= min_ev:
            bets.append(
                ValueBet(
                    outcome=oc, model_prob=mp, fair_prob=fp, odds=o,
                    edge=mp - fp, ev=ev, stake_fraction=stake_fraction(mp, o, k=k, cap=cap),
                )
            )
    return bets
