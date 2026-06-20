from datetime import date
from wc_oracle.data.fixtures import map_team, fetch_upcoming

KNOWN = {"United States", "South Korea", "DR Congo", "Germany", "Brazil"}


def test_map_team_explicit_and_fuzzy_and_passthrough():
    assert map_team("USA", KNOWN) == "United States"
    assert map_team("Congo DR", KNOWN) == "DR Congo"
    assert map_team("Germany", KNOWN) == "Germany"          # exact
    assert map_team("United State", KNOWN) == "United States"   # fuzzy (close miss)
    assert map_team("Atlantis", KNOWN) == "Atlantis"        # unknown -> passthrough


def _fake_day(events):
    return {"events": events}


def test_fetch_upcoming_filters_pre_and_maps_names():
    def fake_fetch(date_str):
        if date_str == "20260620":
            return _fake_day([
                {
                    "date": "2026-06-20T18:00Z",
                    "status": {"type": {"state": "pre"}},
                    "competitions": [{"competitors": [
                        {"homeAway": "home", "team": {"displayName": "USA"}},
                        {"homeAway": "away", "team": {"displayName": "Congo DR"}},
                    ]}],
                },
                {  # in-progress match should be excluded
                    "date": "2026-06-20T20:00Z",
                    "status": {"type": {"state": "in"}},
                    "competitions": [{"competitors": [
                        {"homeAway": "home", "team": {"displayName": "Germany"}},
                        {"homeAway": "away", "team": {"displayName": "Brazil"}},
                    ]}],
                },
            ])
        return _fake_day([])

    fx = fetch_upcoming(KNOWN, days_ahead=2, today=date(2026, 6, 20), fetcher=fake_fetch)
    assert len(fx) == 1
    assert fx[0] == {"date": "2026-06-20", "kickoff": "2026-06-20T18:00Z", "home": "United States", "away": "DR Congo"}


def test_fetch_upcoming_skips_failed_days():
    def boom(_):
        raise RuntimeError("network down")

    assert fetch_upcoming(KNOWN, days_ahead=3, today=date(2026, 6, 20), fetcher=boom) == []
