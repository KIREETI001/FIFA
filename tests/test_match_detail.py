"""Tests for wc_oracle.data.match_detail — all offline (injected fetchers)."""
from __future__ import annotations

from datetime import date

import pytest

from wc_oracle.data.match_detail import parse_summary, fetch_match_detail, event_id_for

# ---------------------------------------------------------------------------
# Synthetic ESPN summary payload
# ---------------------------------------------------------------------------

SAMPLE_SUMMARY = {
    "header": {
        "competitions": [
            {
                "competitors": [
                    {
                        "homeAway": "home",
                        "team": {"id": "1", "displayName": "Brazil"},
                        "linescores": [{"value": 1}, {"value": 2}],  # HT=1, FT=3
                    },
                    {
                        "homeAway": "away",
                        "team": {"id": "2", "displayName": "Germany"},
                        "linescores": [{"value": 0}, {"value": 1}],  # HT=0, FT=1
                    },
                ]
            }
        ]
    },
    "rosters": [
        {
            "homeAway": "home",
            "formation": "4-3-3",
            "roster": [
                {
                    "athlete": {"displayName": "Neymar"},
                    "starter": True,
                    "position": {"abbreviation": "FW"},
                    "jersey": "10",
                    "stats": [
                        {"name": "goalAssists", "displayValue": "1"},
                        {"name": "yellowCards", "displayValue": "0"},
                    ],
                },
                {
                    "athlete": {"displayName": "Alisson"},
                    "starter": True,
                    "position": {"abbreviation": "GK"},
                    "jersey": "1",
                    "stats": [{"name": "saves", "displayValue": "3"}],
                },
                {
                    "athlete": {"displayName": "SubPlayer"},
                    "starter": False,
                    "position": {"abbreviation": "MF"},
                    "jersey": "20",
                    "stats": [],
                },
            ],
        },
        {
            "homeAway": "away",
            "formation": "4-4-2",
            "roster": [
                {
                    "athlete": {"displayName": "Müller"},
                    "starter": True,
                    "position": {"abbreviation": "MF"},
                    "jersey": "25",
                    "stats": [{"name": "foulsCommitted", "displayValue": "2"}],
                },
            ],
        },
    ],
    "keyEvents": [
        {
            "type": {"text": "Goal"},
            "text": "Neymar scores",
            "athlete": {"displayName": "Neymar"},
            "team": {"id": "1", "homeAway": "home"},
            "clock": {"displayValue": "23'"},
        },
        {
            "type": {"text": "Yellow Card"},
            "text": "Booking for Müller",
            "athlete": {"displayName": "Müller"},
            "team": {"id": "2", "homeAway": "away"},
            "clock": {"displayValue": "45'"},
        },
        {
            "type": {"text": "Goal"},
            "text": "Neymar second goal",
            "athlete": {"displayName": "Neymar"},
            "team": {"id": "1", "homeAway": "home"},
            "clock": {"displayValue": "67'"},
        },
    ],
}


# ---------------------------------------------------------------------------
# HT / FT
# ---------------------------------------------------------------------------

def test_parse_summary_ht():
    result = parse_summary(SAMPLE_SUMMARY)
    assert result["ht_home"] == 1
    assert result["ht_away"] == 0


def test_parse_summary_ft():
    result = parse_summary(SAMPLE_SUMMARY)
    assert result["ft_home"] == 3   # linescore sum: 1+2
    assert result["ft_away"] == 1   # linescore sum: 0+1


# ---------------------------------------------------------------------------
# Formations
# ---------------------------------------------------------------------------

def test_parse_summary_formations():
    result = parse_summary(SAMPLE_SUMMARY)
    assert result["formation_home"] == "4-3-3"
    assert result["formation_away"] == "4-4-2"


# ---------------------------------------------------------------------------
# Lineups
# ---------------------------------------------------------------------------

def test_parse_summary_lineups_home_count():
    result = parse_summary(SAMPLE_SUMMARY)
    # 3 players in home roster
    assert len(result["lineups"]["home"]) == 3


def test_parse_summary_lineups_starters_first():
    result = parse_summary(SAMPLE_SUMMARY)
    home = result["lineups"]["home"]
    # Starters come before subs
    starter_indices = [i for i, p in enumerate(home) if p["starter"]]
    sub_indices = [i for i, p in enumerate(home) if not p["starter"]]
    if starter_indices and sub_indices:
        assert max(starter_indices) < min(sub_indices)


def test_parse_summary_lineups_neymar():
    result = parse_summary(SAMPLE_SUMMARY)
    home = result["lineups"]["home"]
    neymar = next((p for p in home if p["name"] == "Neymar"), None)
    assert neymar is not None
    assert neymar["pos"] == "FW"
    assert neymar["starter"] is True
    assert neymar["jersey"] == 10
    assert neymar["stats"]["goalAssists"] == 1
    assert neymar["stats"]["yellowCards"] == 0


def test_parse_summary_lineups_alisson_saves():
    result = parse_summary(SAMPLE_SUMMARY)
    home = result["lineups"]["home"]
    alisson = next((p for p in home if p["name"] == "Alisson"), None)
    assert alisson is not None
    assert alisson["stats"]["saves"] == 3


def test_parse_summary_lineups_muller_fouls():
    result = parse_summary(SAMPLE_SUMMARY)
    away = result["lineups"]["away"]
    muller = next((p for p in away if p["name"] == "Müller"), None)
    assert muller is not None
    assert muller["stats"]["foulsCommitted"] == 2


def test_parse_summary_lineups_away_count():
    result = parse_summary(SAMPLE_SUMMARY)
    assert len(result["lineups"]["away"]) == 1


# ---------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------

def test_parse_summary_scorers_count():
    result = parse_summary(SAMPLE_SUMMARY)
    # 2 Goal events, 1 Yellow Card event (excluded)
    assert len(result["scorers"]) == 2


def test_parse_summary_scorers_neymar_first():
    result = parse_summary(SAMPLE_SUMMARY)
    first = result["scorers"][0]
    assert first["player"] == "Neymar"
    assert first["team"] == "home"
    assert first["minute"] == 23


def test_parse_summary_scorers_second_goal_minute():
    result = parse_summary(SAMPLE_SUMMARY)
    second = result["scorers"][1]
    assert second["minute"] == 67


# ---------------------------------------------------------------------------
# Empty / missing JSON — must not crash
# ---------------------------------------------------------------------------

def test_parse_summary_empty_json():
    result = parse_summary({})
    assert result["ht_home"] is None
    assert result["ht_away"] is None
    assert result["ft_home"] is None
    assert result["ft_away"] is None
    assert result["formation_home"] is None
    assert result["formation_away"] is None
    assert result["lineups"] == {"home": [], "away": []}
    assert result["scorers"] == []


def test_parse_summary_missing_linescores():
    summary = {
        "header": {
            "competitions": [{
                "competitors": [
                    {"homeAway": "home", "team": {"id": "1"}},
                    {"homeAway": "away", "team": {"id": "2"}},
                ]
            }]
        }
    }
    result = parse_summary(summary)
    assert result["ht_home"] is None
    assert result["ft_home"] is None


def test_parse_summary_null_fields():
    """Null / None values in ESPN payload should not crash."""
    summary = {
        "header": None,
        "rosters": None,
        "keyEvents": None,
    }
    result = parse_summary(summary)
    assert result["lineups"] == {"home": [], "away": []}


# ---------------------------------------------------------------------------
# fetch_match_detail (injected fetcher)
# ---------------------------------------------------------------------------

def test_fetch_match_detail_uses_fetcher():
    called_with = []

    def fake_fetcher(event_id: str) -> dict:
        called_with.append(event_id)
        return SAMPLE_SUMMARY

    result = fetch_match_detail("42", fetcher=fake_fetcher)
    assert called_with == ["42"]
    assert result["ft_home"] == 3


# ---------------------------------------------------------------------------
# event_id_for
# ---------------------------------------------------------------------------

def test_event_id_for_found():
    def fake_fetch(date_str: str) -> dict:
        assert date_str == "20260615"
        return {
            "events": [
                {
                    "id": "999",
                    "date": "2026-06-15T18:00Z",
                    "status": {"type": {"state": "post"}},
                    "competitions": [{"competitors": [
                        {"homeAway": "home", "team": {"displayName": "Brazil"}},
                        {"homeAway": "away", "team": {"displayName": "Germany"}},
                    ]}],
                }
            ]
        }

    result = event_id_for(date(2026, 6, 15), "Brazil", "Germany", fetcher=fake_fetch)
    assert result == "999"


def test_event_id_for_not_found():
    def fake_fetch(date_str: str) -> dict:
        return {"events": []}

    result = event_id_for(date(2026, 6, 15), "Brazil", "Germany", fetcher=fake_fetch)
    assert result is None


def test_event_id_for_network_error():
    def boom(date_str: str) -> dict:
        raise RuntimeError("network down")

    result = event_id_for(date(2026, 6, 15), "Brazil", "Germany", fetcher=boom)
    assert result is None


def test_event_id_for_name_mapping():
    """ESPN name 'USA' should match dataset name 'United States'."""
    def fake_fetch(date_str: str) -> dict:
        return {
            "events": [{
                "id": "777",
                "competitions": [{"competitors": [
                    {"homeAway": "home", "team": {"displayName": "USA"}},
                    {"homeAway": "away", "team": {"displayName": "Mexico"}},
                ]}],
            }]
        }

    result = event_id_for(date(2026, 6, 15), "United States", "Mexico", fetcher=fake_fetch)
    assert result == "777"
