"""Tests for wc_oracle.ratings.history — elo_history and latest_ratings."""
from __future__ import annotations
from datetime import date

import pandas as pd
import pytest

from wc_oracle.ratings.history import elo_history, latest_ratings


# ---------------------------------------------------------------------------
# Synthetic fixture
# ---------------------------------------------------------------------------

def make_df() -> pd.DataFrame:
    rows = [
        # Alpha beats Beta 2-0  (2020-01-01)
        {
            "date": date(2020, 1, 1),
            "home_team": "Alpha",
            "away_team": "Beta",
            "home_score": 2,
            "away_score": 0,
            "tournament": "Friendly",
            "neutral": False,
        },
        # Alpha beats Beta 1-0  (2020-02-01)
        {
            "date": date(2020, 2, 1),
            "home_team": "Alpha",
            "away_team": "Beta",
            "home_score": 1,
            "away_score": 0,
            "tournament": "Friendly",
            "neutral": False,
        },
        # Alpha beats Beta 3-0  (2020-03-01)
        {
            "date": date(2020, 3, 1),
            "home_team": "Alpha",
            "away_team": "Beta",
            "home_score": 3,
            "away_score": 0,
            "tournament": "Friendly",
            "neutral": False,
        },
        # Alpha beats Gamma 1-0 (2020-04-01)
        {
            "date": date(2020, 4, 1),
            "home_team": "Alpha",
            "away_team": "Gamma",
            "home_score": 1,
            "away_score": 0,
            "tournament": "Friendly",
            "neutral": False,
        },
        # Beta beats Gamma 2-1  (2020-05-01)
        {
            "date": date(2020, 5, 1),
            "home_team": "Beta",
            "away_team": "Gamma",
            "home_score": 2,
            "away_score": 1,
            "tournament": "Friendly",
            "neutral": False,
        },
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def df():
    return make_df()


@pytest.fixture
def history(df):
    return elo_history(df)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_winning_team_rating_increases(history):
    """Alpha wins 3 consecutive matches against Beta — final rating > first rating."""
    alpha_ratings = [snap["rating"] for snap in history["Alpha"]]
    # The first three snapshots correspond to the three wins over Beta.
    # After each win, Alpha's rating should be strictly higher than before.
    assert alpha_ratings[1] > alpha_ratings[0], "Rating after 2nd match should exceed 1st"
    assert alpha_ratings[2] > alpha_ratings[1], "Rating after 3rd match should exceed 2nd"
    assert history["Alpha"][-1]["rating"] > history["Alpha"][0]["rating"]


def test_snapshot_dates_are_ascending(history):
    """Date strings in Alpha's snapshots must be in non-decreasing order."""
    dates = [snap["date"] for snap in history["Alpha"]]
    assert sorted(dates) == dates


def test_ratings_match_fit_elo(df, history):
    """Last snapshot rating for each team must equal latest_ratings() within 1e-6."""
    final = latest_ratings(df)
    for team, snaps in history.items():
        last_snap_rating = snaps[-1]["rating"]
        assert abs(last_snap_rating - final[team]) < 1e-6, (
            f"Mismatch for {team}: history={last_snap_rating}, latest_ratings={final[team]}"
        )


def test_teams_filter_restricts_output(df):
    """Passing teams={'Alpha'} returns only Alpha; Beta and Gamma are absent."""
    result = elo_history(df, teams={"Alpha"})
    assert "Alpha" in result
    assert "Beta" not in result
    assert "Gamma" not in result
    # Alpha's rating should still be correct (all matches were processed).
    full = elo_history(df)
    assert abs(result["Alpha"][-1]["rating"] - full["Alpha"][-1]["rating"]) < 1e-6


def test_both_teams_get_snapshots_per_match(history):
    """Every match adds a snapshot for BOTH home and away; Alpha played 4 matches."""
    # Alpha: home in matches 1-4, never away → 4 snapshots
    assert len(history["Alpha"]) == 4
    # Beta: away in matches 1-3, home in match 5 → 4 snapshots
    assert len(history["Beta"]) == 4
    # Gamma: away in matches 4 and 5 → 2 snapshots
    assert len(history["Gamma"]) == 2


def test_latest_ratings_sanity(df):
    """Alpha > 1500 after 4 wins; Beta < 1500 after net losses."""
    final = latest_ratings(df)
    assert final["Alpha"] > 1500.0, "Alpha should gain rating after consistent wins"
    assert final["Beta"] < 1500.0, "Beta should lose rating after net losses"
