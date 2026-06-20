"""Fetch UPCOMING WC2026 fixtures (free, no key) so we can predict matches that
haven't been played yet.

Source: ESPN's public scoreboard API for competition slug `fifa.world`. Each day
returns events with two competitors and a status state ("pre" = not started).
ESPN team names are mapped to the historical dataset's names so the engine
recognizes them; unmapped names fall back to a fuzzy match.
"""
from __future__ import annotations

import difflib
from datetime import date, timedelta
from typing import Callable, Iterable

ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/scoreboard"

# ESPN spelling -> martj42 dataset spelling
NAME_MAP = {
    "Congo DR": "DR Congo",
    "USA": "United States",
    "Korea Republic": "South Korea",
    "IR Iran": "Iran",
    "Czechia": "Czech Republic",
    "Turkiye": "Turkey",
    "Türkiye": "Turkey",
    "Cabo Verde": "Cape Verde",
    "Côte d'Ivoire": "Ivory Coast",
}

HOSTS = {"United States", "Canada", "Mexico"}


def map_team(name: str, known: Iterable[str]) -> str:
    """Map an ESPN team name to the dataset's spelling (exact map, then fuzzy)."""
    n = NAME_MAP.get(name, name)
    known = set(known)
    if n in known:
        return n
    match = difflib.get_close_matches(n, list(known), n=1, cutoff=0.85)
    return match[0] if match else n


def _espn_fetch(date_str: str) -> dict:
    import requests

    resp = requests.get(ESPN_URL, params={"dates": date_str}, timeout=20)
    resp.raise_for_status()
    return resp.json()


def fetch_upcoming(
    known_teams: Iterable[str],
    *,
    days_ahead: int = 10,
    today: date | None = None,
    fetcher: Callable[[str], dict] | None = None,
) -> list[dict]:
    """Return upcoming (not-yet-started) fixtures over the next `days_ahead` days.

    Each item: {"date": ISO, "home": str, "away": str} with names mapped to the
    dataset. `fetcher` is injectable for tests. Network errors for a single day
    are skipped (best-effort).
    """
    today = today or date.today()
    fetch = fetcher or _espn_fetch
    known = set(known_teams)
    seen: set[tuple] = set()
    out: list[dict] = []

    for i in range(days_ahead):
        d = today + timedelta(days=i)
        try:
            data = fetch(d.strftime("%Y%m%d"))
        except Exception:
            continue
        for ev in data.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            state = ev.get("status", {}).get("type", {}).get("state")
            if state != "pre":
                continue  # only future/not-started matches
            home = away = None
            for c in comp.get("competitors", []):
                nm = map_team(c.get("team", {}).get("displayName", ""), known)
                if c.get("homeAway") == "home":
                    home = nm
                elif c.get("homeAway") == "away":
                    away = nm
            if not home or not away:
                continue
            if home not in known or away not in known:
                continue  # skip placeholder/TBD knockout slots (e.g. "Group A 2nd Place")
            full = ev.get("date") or ""  # full ISO kickoff timestamp
            md = full[:10]
            key = (md, home, away)
            if key in seen:
                continue
            seen.add(key)
            out.append({"date": md, "kickoff": full, "home": home, "away": away})
    return out
