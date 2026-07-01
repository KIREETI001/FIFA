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


# ---------------------------------------------------------------------------
# WC 2026 full team set (dataset spelling) — used by fetch_all_fixtures
# ---------------------------------------------------------------------------
WC2026_TEAMS = {
    "United States", "Canada", "Mexico", "Argentina", "Brazil", "Ecuador",
    "Uruguay", "Bolivia", "Colombia", "Venezuela", "Chile", "Peru", "Paraguay",
    "Morocco", "Senegal", "Nigeria", "DR Congo", "Cameroon", "South Africa",
    "Egypt", "Ghana", "Tunisia", "Ivory Coast", "Mali", "Germany", "Spain",
    "France", "Portugal", "England", "Netherlands", "Belgium", "Italy",
    "Switzerland", "Croatia", "Austria", "Serbia", "Denmark", "Norway",
    "Hungary", "Slovakia", "Czech Republic", "Turkey", "Iran", "Saudi Arabia",
    "Japan", "South Korea", "Australia", "New Zealand", "Panama",
}

_PLACEHOLDER_TOKENS = frozenset([
    "winner", "runner", "place", "group", "best", "tbd", "loser", "3rd",
])


def _is_placeholder(name: str) -> bool:
    """Return True if the name looks like a bracket slot rather than a real team."""
    low = name.lower()
    if "/" in low:
        return True
    return any(tok in low for tok in _PLACEHOLDER_TOKENS)


_STAGE_MAP = [
    ("round of 32", "R32"),
    ("round of 16", "R16"),
    ("quarter", "QF"),
    ("semifinal", "SF"),
    ("semi-final", "SF"),
    ("semi final", "SF"),
    ("final", "Final"),
]


def _infer_stage(date_str: str, comp: dict) -> str:
    """Infer knockout stage from ESPN competition metadata or date."""
    # Collect candidate text fields from ESPN
    sources = [
        comp.get("type", {}).get("text", ""),
        comp.get("type", {}).get("description", ""),
    ]
    for n in comp.get("notes", []):
        sources.append(n.get("headline", "") or "")
        sources.append(n.get("text", "") or "")
    for grp in comp.get("groups", []):
        sources.append(grp.get("shortName", "") or "")
        sources.append(grp.get("name", "") or "")

    for src in sources:
        low = src.lower()
        for token, label in _STAGE_MAP:
            if token in low:
                return label

    # Date-based fallback
    if date_str <= "2026-06-26":
        return "group"
    return "knockout"


def _extract_group_label(comp: dict) -> str:
    """Try to extract a group label like 'Group A' from ESPN competition data."""
    for grp in comp.get("groups", []):
        val = grp.get("shortName") or grp.get("name") or ""
        if val:
            return str(val)
    for n in comp.get("notes", []):
        h = n.get("headline", "") or n.get("text", "") or ""
        if "group" in h.lower():
            return str(h)
    return ""


def fetch_all_fixtures(
    today: "date | None" = None,
    end: "date | None" = None,
    fetcher: "Callable[[str], dict] | None" = None,
    known_teams: "Iterable[str] | None" = None,
) -> list[dict]:
    """Fetch ALL WC2026 fixtures (every state: pre/in/post) from ESPN.

    Sweeps from 2026-06-11 to `end` (default 2026-07-20), one ESPN scoreboard
    request per day.  Returns a deduplicated list of event dicts with fields:

        date, kickoff, home, away, home_raw, away_raw, status, stage,
        is_placeholder, event_id, group_label
    """
    start = date(2026, 6, 11)
    if end is None:
        end = date(2026, 7, 20)
    fetch = fetcher or _espn_fetch
    known = set(known_teams) if known_teams is not None else WC2026_TEAMS

    seen_ids: set[str] = set()
    out: list[dict] = []

    d = start
    while d <= end:
        date_str = d.strftime("%Y%m%d")
        try:
            data = fetch(date_str)
        except Exception:
            d += timedelta(days=1)
            continue

        for ev in data.get("events", []):
            eid = str(ev.get("id", ""))
            if not eid or eid in seen_ids:
                continue
            seen_ids.add(eid)

            comp = (ev.get("competitions") or [{}])[0]
            state = ev.get("status", {}).get("type", {}).get("state", "pre")
            full_date = ev.get("date", "")
            md = full_date[:10] if full_date else d.isoformat()

            home_raw = away_raw = ""
            home_mapped = away_mapped = ""
            home_ph = away_ph = False
            home_goals_val = away_goals_val = None

            for c in comp.get("competitors", []):
                raw = c.get("team", {}).get("displayName", "")
                ph = _is_placeholder(raw)
                mapped = raw if ph else map_team(raw, known)
                # Extract score if available (ESPN uses "score" on each competitor)
                score_str = c.get("score")
                try:
                    score_int = int(score_str) if score_str is not None else None
                except (ValueError, TypeError):
                    score_int = None
                if c.get("homeAway") == "home":
                    home_raw, home_mapped, home_ph = raw, mapped, ph
                    home_goals_val = score_int
                elif c.get("homeAway") == "away":
                    away_raw, away_mapped, away_ph = raw, mapped, ph
                    away_goals_val = score_int

            is_ph = home_ph or away_ph
            stage = _infer_stage(md, comp)
            group_label = _extract_group_label(comp)

            # Attach goals for in-progress and completed matches (live scores);
            # "pre" matches report score "0" as a placeholder, not a real goal.
            hg = home_goals_val if state in ("in", "post") else None
            ag = away_goals_val if state in ("in", "post") else None

            out.append({
                "date": md,
                "kickoff": full_date,
                "home": home_mapped,
                "away": away_mapped,
                "home_raw": home_raw,
                "away_raw": away_raw,
                "home_goals": hg,
                "away_goals": ag,
                "status": state,
                "stage": stage,
                "is_placeholder": is_ph,
                "event_id": eid,
                "group_label": group_label,
            })

        d += timedelta(days=1)

    return out
