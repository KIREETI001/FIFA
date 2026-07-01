from datetime import date
from wc_oracle.data.fixtures import map_team, fetch_upcoming, fetch_all_fixtures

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


# ---------------------------------------------------------------------------
# fetch_all_fixtures tests
# ---------------------------------------------------------------------------

def test_fetch_all_fixtures_all_states():
    """Both 'pre' and 'post' events should be returned (all states included)."""
    def fake_fetch(date_str):
        if date_str == "20260611":
            return {"events": [
                {
                    "id": "101",
                    "date": "2026-06-11T20:00Z",
                    "status": {"type": {"state": "post"}},
                    "competitions": [{"competitors": [
                        {"homeAway": "home", "team": {"displayName": "Brazil"}},
                        {"homeAway": "away", "team": {"displayName": "Germany"}},
                    ]}],
                },
                {
                    "id": "102",
                    "date": "2026-06-11T22:00Z",
                    "status": {"type": {"state": "pre"}},
                    "competitions": [{"competitors": [
                        {"homeAway": "home", "team": {"displayName": "France"}},
                        {"homeAway": "away", "team": {"displayName": "Spain"}},
                    ]}],
                },
            ]}
        return {"events": []}

    result = fetch_all_fixtures(
        end=date(2026, 6, 11),
        fetcher=fake_fetch,
    )
    assert len(result) == 2
    by_id = {r["event_id"]: r for r in result}
    assert by_id["101"]["status"] == "post"
    assert by_id["102"]["status"] == "pre"
    assert all(r["event_id"] for r in result)


def test_fetch_all_fixtures_placeholder_detection():
    """Names containing 'Winner' or 'Runner' set is_placeholder=True."""
    def fake_fetch(date_str):
        if date_str == "20260701":
            return {"events": [{
                "id": "200",
                "date": "2026-07-01T18:00Z",
                "status": {"type": {"state": "pre"}},
                "competitions": [{"competitors": [
                    {"homeAway": "home", "team": {"displayName": "Winner Group A"}},
                    {"homeAway": "away", "team": {"displayName": "Runner-up Group B"}},
                ]}],
            }]}
        return {"events": []}

    result = fetch_all_fixtures(
        end=date(2026, 7, 1),
        fetcher=fake_fetch,
    )
    placeholders = [r for r in result if r["is_placeholder"]]
    assert len(placeholders) == 1
    assert placeholders[0]["event_id"] == "200"


def test_fetch_all_fixtures_stage_inference():
    """date ≤ 2026-06-26 → 'group'; ESPN type text 'Round of 32' → 'R32'."""
    def fake_fetch(date_str):
        if date_str == "20260620":
            return {"events": [{
                "id": "301",
                "date": "2026-06-20T18:00Z",
                "status": {"type": {"state": "post"}},
                "competitions": [{"competitors": [
                    {"homeAway": "home", "team": {"displayName": "Brazil"}},
                    {"homeAway": "away", "team": {"displayName": "Germany"}},
                ]}],
            }]}
        if date_str == "20260628":
            return {"events": [{
                "id": "302",
                "date": "2026-06-28T18:00Z",
                "status": {"type": {"state": "pre"}},
                "competitions": [{
                    "type": {"text": "Round of 32"},
                    "competitors": [
                        {"homeAway": "home", "team": {"displayName": "France"}},
                        {"homeAway": "away", "team": {"displayName": "Spain"}},
                    ],
                }],
            }]}
        return {"events": []}

    result = fetch_all_fixtures(
        end=date(2026, 6, 28),
        fetcher=fake_fetch,
    )
    by_id = {r["event_id"]: r for r in result}
    assert by_id["301"]["stage"] == "group"
    assert by_id["302"]["stage"] == "R32"


def test_fetch_all_fixtures_live_score_captured():
    """In-progress ('in' state) matches should carry the live ESPN score, not None."""
    def fake_fetch(date_str):
        if date_str == "20260701":
            return {"events": [{
                "id": "760495",
                "date": "2026-07-01T16:00Z",
                "status": {"type": {"state": "in"}},
                "competitions": [{"competitors": [
                    {"homeAway": "home", "team": {"displayName": "England"}, "score": "0"},
                    {"homeAway": "away", "team": {"displayName": "Congo DR"}, "score": "1"},
                ]}],
            }]}
        return {"events": []}

    result = fetch_all_fixtures(end=date(2026, 7, 1), fetcher=fake_fetch)
    assert len(result) == 1
    fx = result[0]
    assert fx["status"] == "in"
    assert fx["home_goals"] == 0
    assert fx["away_goals"] == 1


def test_fetch_all_fixtures_dedup():
    """Same event_id returned on two consecutive days appears only once."""
    def fake_fetch(date_str):
        if date_str in ("20260611", "20260612"):
            return {"events": [{
                "id": "999",
                "date": "2026-06-11T18:00Z",
                "status": {"type": {"state": "post"}},
                "competitions": [{"competitors": [
                    {"homeAway": "home", "team": {"displayName": "Brazil"}},
                    {"homeAway": "away", "team": {"displayName": "Germany"}},
                ]}],
            }]}
        return {"events": []}

    result = fetch_all_fixtures(
        end=date(2026, 6, 12),
        fetcher=fake_fetch,
    )
    assert len(result) == 1
    assert result[0]["event_id"] == "999"
