"""Tests for wc_oracle.projections.project_detail."""
from __future__ import annotations

import numpy as np
import pytest

from wc_oracle.projections import project_detail


# ---------------------------------------------------------------------------
# Stub model: grid argmax at [1, 0] (home scores 1, away scores 0)
# ---------------------------------------------------------------------------

class StubModel:
    def scoreline_grid(self, home: str, away: str, max_goals: int = 10) -> np.ndarray:
        g = np.zeros((11, 11))
        g[1, 0] = 0.50  # most likely: 1-0
        g[0, 0] = 0.30
        g[2, 0] = 0.20
        return g / g.sum()


class BrokenModel:
    def scoreline_grid(self, home: str, away: str, max_goals: int = 10) -> np.ndarray:
        raise RuntimeError("model error")


# ---------------------------------------------------------------------------
# Stub lineups
# ---------------------------------------------------------------------------

STUB_HOME_LINEUP = {
    "formation": "4-3-3",
    "players": [
        {"name": "PlayerA", "pos": "FW", "starter": True, "jersey": 9, "stats": {}},
        {"name": "PlayerB", "pos": "MF", "starter": True, "jersey": 8, "stats": {}},
        {"name": "PlayerC", "pos": "GK", "starter": True, "jersey": 1, "stats": {}},
        {"name": "PlayerD", "pos": "FW", "starter": False, "jersey": 11, "stats": {}},
    ],
}

STUB_AWAY_LINEUP = {
    "formation": "4-4-2",
    "players": [
        {"name": "PlayerX", "pos": "FW", "starter": True, "jersey": 10, "stats": {}},
        {"name": "PlayerY", "pos": "MF", "starter": True, "jersey": 7, "stats": {}},
        {"name": "PlayerZ", "pos": "GK", "starter": True, "jersey": 1, "stats": {}},
    ],
}


# ---------------------------------------------------------------------------
# FT / HT
# ---------------------------------------------------------------------------

def test_project_detail_ft():
    result = project_detail("TeamA", "TeamB", StubModel(), STUB_HOME_LINEUP, STUB_AWAY_LINEUP)
    assert result["ft_home"] == 1
    assert result["ft_away"] == 0


def test_project_detail_ht():
    result = project_detail("TeamA", "TeamB", StubModel(), STUB_HOME_LINEUP, STUB_AWAY_LINEUP)
    # ht = round(ft * 0.45): round(1 * 0.45) = round(0.45) = 0
    assert result["ht_home"] == round(1 * 0.45)  # == 0
    assert result["ht_away"] == round(0 * 0.45)  # == 0


# ---------------------------------------------------------------------------
# Formations
# ---------------------------------------------------------------------------

def test_project_detail_formations():
    result = project_detail("TeamA", "TeamB", StubModel(), STUB_HOME_LINEUP, STUB_AWAY_LINEUP)
    assert result["formation_home"] == "4-3-3"
    assert result["formation_away"] == "4-4-2"


# ---------------------------------------------------------------------------
# kind
# ---------------------------------------------------------------------------

def test_project_detail_kind():
    result = project_detail("TeamA", "TeamB", StubModel(), STUB_HOME_LINEUP, STUB_AWAY_LINEUP)
    assert result["kind"] == "projected"


# ---------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------

def test_project_detail_scorers_include_forwards():
    result = project_detail("TeamA", "TeamB", StubModel(), STUB_HOME_LINEUP, STUB_AWAY_LINEUP)
    scorer_names = [s["player"] for s in result["scorers"]]
    # PlayerA is a starter FW (home) — must be included
    assert "PlayerA" in scorer_names
    # PlayerX is a starter FW (away) — must be included
    assert "PlayerX" in scorer_names


def test_project_detail_scorers_no_sub_forwards():
    """PlayerD is a non-starter FW; should NOT appear when starters exist."""
    result = project_detail("TeamA", "TeamB", StubModel(), STUB_HOME_LINEUP, STUB_AWAY_LINEUP)
    scorer_names = [s["player"] for s in result["scorers"]]
    assert "PlayerD" not in scorer_names


def test_project_detail_scorers_forwards_before_mids():
    """Forwards should appear before midfielders in scorer list for the same side."""
    result = project_detail("TeamA", "TeamB", StubModel(), STUB_HOME_LINEUP, STUB_AWAY_LINEUP)
    home_scorers = [s for s in result["scorers"] if s["team"] == "home"]
    names = [s["player"] for s in home_scorers]
    # PlayerA (FW) should appear before PlayerB (MF) in home scorers
    if "PlayerA" in names and "PlayerB" in names:
        assert names.index("PlayerA") < names.index("PlayerB")


def test_project_detail_scorer_minutes_are_none():
    result = project_detail("TeamA", "TeamB", StubModel(), STUB_HOME_LINEUP, STUB_AWAY_LINEUP)
    for s in result["scorers"]:
        assert s["minute"] is None


def test_project_detail_scorer_team_labels():
    result = project_detail("TeamA", "TeamB", StubModel(), STUB_HOME_LINEUP, STUB_AWAY_LINEUP)
    for s in result["scorers"]:
        assert s["team"] in ("home", "away")


# ---------------------------------------------------------------------------
# Lineups passthrough
# ---------------------------------------------------------------------------

def test_project_detail_lineups_passthrough():
    result = project_detail("TeamA", "TeamB", StubModel(), STUB_HOME_LINEUP, STUB_AWAY_LINEUP)
    assert result["lineups"]["home"] == STUB_HOME_LINEUP["players"]
    assert result["lineups"]["away"] == STUB_AWAY_LINEUP["players"]


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_project_detail_empty_lineups():
    """Empty lineup dicts must not crash; ft/ht still computed from model."""
    result = project_detail("TeamA", "TeamB", StubModel(), {}, {})
    assert result["ft_home"] == 1
    assert result["ft_away"] == 0
    assert result["lineups"] == {"home": [], "away": []}
    assert result["scorers"] == []
    assert result["formation_home"] is None
    assert result["formation_away"] is None


def test_project_detail_model_failure_fallback():
    """A model that raises must fall back gracefully to 1-0 projection."""
    result = project_detail("TeamA", "TeamB", BrokenModel(), {}, {})
    # Fallback grid has 1-0 as argmax
    assert result["ft_home"] == 1
    assert result["ft_away"] == 0
    assert result["kind"] == "projected"


def test_project_detail_2_0_ft():
    """Verify with a different grid shape (argmax at 2-0)."""
    class Model20:
        def scoreline_grid(self, home, away, max_goals=10):
            g = np.zeros((11, 11))
            g[2, 0] = 0.8
            g[1, 0] = 0.2
            return g / g.sum()

    result = project_detail("TeamA", "TeamB", Model20(), {}, {})
    assert result["ft_home"] == 2
    assert result["ft_away"] == 0
    # ht = round(2 * 0.45) = round(0.9) = 1
    assert result["ht_home"] == 1
