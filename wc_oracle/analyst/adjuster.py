"""LLM analyst layer — a BOUNDED ADJUSTER, never a predictor.

Design (from research on LLM calibration):
- The statistical model owns the probability. The LLM only nudges it within a
  small bound (default +/-10 percentage points) based on qualitative signal it
  can see that the stats can't (confirmed injuries, lineups, motivation).
- It must reason BEFORE giving numbers, and return strict JSON.
- Every adjustment is clamped and renormalized so the LLM can never produce an
  invalid or wildly overconfident probability.
- Runs interactively (no key) or automatically via the Anthropic API (Haiku).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from wc_oracle.types import Prediction

DEFAULT_MAX_SHIFT = 0.10
DEFAULT_MODEL = "claude-haiku-4-5-20251001"


@dataclass(frozen=True)
class Adjustment:
    delta_home: float
    delta_draw: float
    delta_away: float
    rationale: str = ""
    confidence: float = 0.0  # 0..1, the LLM's confidence in its own adjustment


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def apply_adjustment(
    base: Prediction, adj: Adjustment, max_shift: float = DEFAULT_MAX_SHIFT
) -> Prediction:
    """Apply a bounded adjustment to a base prediction, then renormalize.

    Each delta is clamped to [-max_shift, +max_shift]; probabilities are floored
    at 0 and renormalized to sum to 1. The base always dominates — the LLM can
    only tilt, never overrule.
    """
    dh = _clamp(adj.delta_home, -max_shift, max_shift)
    dd = _clamp(adj.delta_draw, -max_shift, max_shift)
    da = _clamp(adj.delta_away, -max_shift, max_shift)
    h = max(0.0, base.p_home + dh)
    d = max(0.0, base.p_draw + dd)
    a = max(0.0, base.p_away + da)
    s = h + d + a
    if s <= 0:
        return base
    return Prediction(h / s, d / s, a / s)


def build_analyst_prompt(home: str, away: str, base: Prediction, context: str = "") -> str:
    """Prompt that anchors the LLM on the base and asks for a bounded delta."""
    return (
        f"You are a football analyst refining a STATISTICAL model's prediction for "
        f"{home} (home) vs {away} (away).\n\n"
        f"The model's calibrated probabilities are:\n"
        f"  Home win: {base.p_home:.0%}\n  Draw: {base.p_draw:.0%}\n  Away win: {base.p_away:.0%}\n\n"
        f"Team news / context to consider (may be empty):\n{context or '(none provided)'}\n\n"
        "Your job is NOT to predict from scratch. Treat the model as the base rate and only "
        "ADJUST it for time-sensitive qualitative signal the model cannot see (confirmed "
        "injuries/suspensions to key players, confirmed lineups, fixture congestion, clear "
        "motivation differences). If the news is already likely priced in or you have nothing "
        "concrete, return zeros.\n\n"
        f"Each delta must be within +/-{DEFAULT_MAX_SHIFT:.2f} (i.e. at most 10 points). "
        "Reason first, then give numbers. Respond with ONLY this JSON:\n"
        '{\n  "rationale": "<1-3 sentences of reasoning>",\n'
        '  "delta_home": <float>,\n  "delta_draw": <float>,\n  "delta_away": <float>,\n'
        '  "confidence": <0..1>\n}'
    )


def parse_adjustment(text: str) -> Adjustment:
    """Parse the analyst's JSON (tolerant of code fences / surrounding prose)."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object found in analyst response")
    obj = json.loads(text[start : end + 1])
    return Adjustment(
        delta_home=float(obj.get("delta_home", 0.0)),
        delta_draw=float(obj.get("delta_draw", 0.0)),
        delta_away=float(obj.get("delta_away", 0.0)),
        rationale=str(obj.get("rationale", "")),
        confidence=float(obj.get("confidence", 0.0)),
    )


def run_analyst(
    home: str,
    away: str,
    base: Prediction,
    context: str = "",
    *,
    model: str = DEFAULT_MODEL,
    max_shift: float = DEFAULT_MAX_SHIFT,
) -> tuple[Prediction, Adjustment]:
    """Call the Anthropic API to get a bounded adjustment and apply it.

    Requires ANTHROPIC_API_KEY in the environment and the `anthropic` package.
    Returns (adjusted_prediction, adjustment). On any failure, returns the base
    unchanged with a zero adjustment (fail-safe: never worse than the model).
    """
    try:
        import anthropic  # lazy: optional dependency

        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=model,
            max_tokens=400,
            messages=[{"role": "user", "content": build_analyst_prompt(home, away, base, context)}],
        )
        text = "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")
        adj = parse_adjustment(text)
        return apply_adjustment(base, adj, max_shift=max_shift), adj
    except Exception:
        zero = Adjustment(0.0, 0.0, 0.0, rationale="analyst unavailable; base used", confidence=0.0)
        return base, zero
