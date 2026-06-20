"""Parse ESPN match summary API into the wco_match_detail contract.

Source: GET https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/summary?event={id}

Public API
----------
    parse_summary(summary_json: dict) -> dict
    fetch_match_detail(event_id: str, fetcher=None) -> dict
    event_id_for(date_val: date, home: str, away: str, fetcher=None) -> str | None

Contract returned by parse_summary
-----------------------------------
{
  "ht_home": int | None,
  "ht_away": int | None,
  "ft_home": int | None,
  "ft_away": int | None,
  "formation_home": str | None,
  "formation_away": str | None,
  "lineups": {
    "home": [{"name": str, "pos": str, "starter": bool, "jersey": int | None,
              "stats": {"saves": int, "shotsOnTarget": int, "goalAssists": int,
                        "yellowCards": int, "redCards": int, "foulsCommitted": int}}],
    "away": [...]
  },
  "scorers": [{"team": "home"|"away", "player": str, "minute": int|None}]
}
"""
from __future__ import annotations

import re
from datetime import date
from typing import Callable

SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/summary"
SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/fifa.world/scoreboard"

# Normalise ESPN stat names (lowercase, stripped) to our canonical field names
_STAT_MAP: dict[str, str] = {
    "saves": "saves",
    "shotsonTarget": "shotsOnTarget",
    "shotsontarget": "shotsOnTarget",
    "shotontarget": "shotsOnTarget",
    "shotonTarget": "shotsOnTarget",
    "goalassists": "goalAssists",
    "goalassist": "goalAssists",
    "assists": "goalAssists",
    "assist": "goalAssists",
    "yellowcards": "yellowCards",
    "yellowcard": "yellowCards",
    "redcards": "redCards",
    "redcard": "redCards",
    "foulscommitted": "foulsCommitted",
    "foulcommitted": "foulsCommitted",
    "fouls": "foulsCommitted",
}

_STAT_DEFAULTS: dict[str, int] = {
    "saves": 0,
    "shotsOnTarget": 0,
    "goalAssists": 0,
    "yellowCards": 0,
    "redCards": 0,
    "foulsCommitted": 0,
}


def _parse_int(val: object) -> int:
    """Parse a display value like '2' or '2.0' to int; return 0 on failure."""
    try:
        cleaned = re.sub(r"[^0-9]", "", str(val))
        return int(cleaned) if cleaned else 0
    except (ValueError, TypeError):
        return 0


def _norm_stat_key(raw: str) -> str:
    """Normalise a stat key to lowercase with underscores/spaces stripped."""
    return raw.lower().replace("_", "").replace(" ", "").replace("-", "")


def _parse_stats(stats_list: list) -> dict:
    out = dict(_STAT_DEFAULTS)
    for s in stats_list:
        raw_name = str(s.get("name", ""))
        normed = _norm_stat_key(raw_name)
        mapped = _STAT_MAP.get(normed)
        if mapped:
            out[mapped] = _parse_int(s.get("displayValue", "0"))
    return out


def _parse_lineups(rosters: list) -> dict:
    home_players: list[dict] = []
    away_players: list[dict] = []

    for roster in rosters:
        side = roster.get("homeAway", "")
        players_raw = roster.get("roster", [])
        players: list[dict] = []
        for p in players_raw:
            athlete = p.get("athlete") or {}
            name = str(athlete.get("displayName", ""))
            position = p.get("position") or {}
            pos = str(position.get("abbreviation", ""))
            starter = bool(p.get("starter", False))
            jersey_raw = p.get("jersey")
            try:
                jersey: int | None = int(jersey_raw) if jersey_raw is not None else None
            except (ValueError, TypeError):
                jersey = None
            stats = _parse_stats(p.get("stats") or [])
            players.append({
                "name": name,
                "pos": pos,
                "starter": starter,
                "jersey": jersey,
                "stats": stats,
            })
        # Starters first
        players.sort(key=lambda x: not x["starter"])
        if side == "home":
            home_players = players
        elif side == "away":
            away_players = players

    return {"home": home_players, "away": away_players}


def _parse_ht_ft(header: dict) -> tuple[int | None, int | None, int | None, int | None]:
    """Return (ht_home, ht_away, ft_home, ft_away) from header.competitions."""
    ht_home = ht_away = ft_home = ft_away = None
    try:
        comps = header.get("competitions") or []
        if not comps:
            return ht_home, ht_away, ft_home, ft_away
        competitors = comps[0].get("competitors") or []
        for c in competitors:
            side = c.get("homeAway", "")
            ls = c.get("linescores") or []
            if not ls:
                continue
            # ESPN linescores use "displayValue" (e.g. {"displayValue": "1"}); fall back to "value".
            ht_val: int | None = _parse_int(ls[0].get("displayValue", ls[0].get("value", 0))) if ls else None
            ft_val: int | None = sum(_parse_int(x.get("displayValue", x.get("value", 0))) for x in ls) if ls else None
            if side == "home":
                ht_home = ht_val
                ft_home = ft_val
            elif side == "away":
                ht_away = ht_val
                ft_away = ft_val
    except Exception:
        pass
    return ht_home, ht_away, ft_home, ft_away


def _find_team_side(team: dict, competitors: list) -> str | None:
    """Match a keyEvent's team dict to 'home' or 'away'."""
    # Direct homeAway field on the event's team dict
    side = team.get("homeAway")
    if side in ("home", "away"):
        return side
    # Fallback: match by team.id against competitors list
    tid = str(team.get("id", ""))
    if tid:
        for c in competitors:
            c_team = c.get("team") or {}
            if str(c_team.get("id", "")) == tid:
                return c.get("homeAway")
    return None


def _parse_scorers(key_events: list, competitors: list) -> list[dict]:
    scorers: list[dict] = []
    for ev in key_events:
        type_text = str((ev.get("type") or {}).get("text", "")).lower()
        text = str(ev.get("text", "")).lower()
        if "goal" not in type_text and "goal" not in text:
            continue
        # ESPN puts the scorer (and assisters) in "participants" (or "athletesInvolved"); first = scorer.
        involved = ev.get("participants") or ev.get("athletesInvolved") or []
        player = ""
        if involved:
            a0 = involved[0] or {}
            player = str(a0.get("displayName") or (a0.get("athlete") or {}).get("displayName") or "")
        if not player:
            athlete = ev.get("athlete") or {}
            player = str(athlete.get("displayName", ""))
        clock = ev.get("clock") or {}
        clock_str = str(clock.get("displayValue", ""))
        minute_digits = re.sub(r"[^0-9]", "", clock_str)
        minute: int | None = int(minute_digits) if minute_digits else None
        team = ev.get("team") or {}
        side = _find_team_side(team, competitors)
        if side is None and involved:
            side = _find_team_side((involved[0] or {}).get("team") or {}, competitors)
        scorers.append({
            "team": side or "unknown",
            "player": player,
            "minute": minute,
        })
    return scorers


def parse_summary(summary_json: dict) -> dict:
    """Parse an ESPN match summary JSON blob into the wco_match_detail contract.

    All fields are extracted defensively; missing ESPN fields yield None/empty.
    """
    header = summary_json.get("header") or {}
    rosters = summary_json.get("rosters") or []
    key_events = summary_json.get("keyEvents") or []

    # HT / FT
    ht_home, ht_away, ft_home, ft_away = _parse_ht_ft(header)

    # Formations
    formation_home: str | None = None
    formation_away: str | None = None
    for r in rosters:
        side = r.get("homeAway", "")
        f = r.get("formation") or None
        if side == "home":
            formation_home = f
        elif side == "away":
            formation_away = f

    # Lineups
    lineups = _parse_lineups(rosters)

    # Competitors list for scorer side-detection
    try:
        competitors = (header.get("competitions") or [{}])[0].get("competitors") or []
    except Exception:
        competitors = []

    # Scorers
    scorers = _parse_scorers(key_events, competitors)

    return {
        "ht_home": ht_home,
        "ht_away": ht_away,
        "ft_home": ft_home,
        "ft_away": ft_away,
        "formation_home": formation_home,
        "formation_away": formation_away,
        "lineups": lineups,
        "scorers": scorers,
    }


# ---------------------------------------------------------------------------
# Network helpers
# ---------------------------------------------------------------------------

def _default_summary_fetch(event_id: str) -> dict:
    import requests
    resp = requests.get(SUMMARY_URL, params={"event": event_id}, timeout=20)
    resp.raise_for_status()
    return resp.json()


def _default_scoreboard_fetch(date_str: str) -> dict:
    import requests
    resp = requests.get(SCOREBOARD_URL, params={"dates": date_str}, timeout=20)
    resp.raise_for_status()
    return resp.json()


def fetch_match_detail(
    event_id: str,
    fetcher: Callable[[str], dict] | None = None,
) -> dict:
    """GET ESPN summary for *event_id* and return :func:`parse_summary` result.

    Parameters
    ----------
    event_id:
        ESPN event id (e.g. ``"695897736"``).
    fetcher:
        Injectable callable ``(event_id: str) -> dict`` for testing.
        Defaults to the real ESPN summary endpoint.
    """
    fetch = fetcher if fetcher is not None else _default_summary_fetch
    data = fetch(event_id)
    return parse_summary(data)


def event_id_for(
    date_val: date,
    home: str,
    away: str,
    fetcher: Callable[[str], dict] | None = None,
) -> str | None:
    """Return the ESPN event id for a match on *date_val* between *home* and *away*.

    Queries the ESPN scoreboard for the given date and matches teams by name
    (using :func:`~wc_oracle.data.fixtures.map_team` for normalisation).
    Returns ``None`` if not found or network fails.

    Parameters
    ----------
    date_val:
        Match date (UTC).
    home, away:
        Team names in dataset spelling (will be re-normalised via map_team).
    fetcher:
        Injectable callable ``(date_str: str) -> dict`` for testing.
    """
    from wc_oracle.data.fixtures import map_team, WC2026_TEAMS

    fetch = fetcher if fetcher is not None else _default_scoreboard_fetch
    date_str = date_val.strftime("%Y%m%d")
    try:
        data = fetch(date_str)
    except Exception:
        return None

    home_norm = map_team(home, WC2026_TEAMS).lower()
    away_norm = map_team(away, WC2026_TEAMS).lower()

    for ev in data.get("events") or []:
        comp = ((ev.get("competitions") or [{}])[0])
        ev_home = ev_away = None
        for c in comp.get("competitors") or []:
            raw = (c.get("team") or {}).get("displayName", "")
            mapped = map_team(raw, WC2026_TEAMS).lower()
            if c.get("homeAway") == "home":
                ev_home = mapped
            elif c.get("homeAway") == "away":
                ev_away = mapped
        if ev_home == home_norm and ev_away == away_norm:
            eid = str(ev.get("id", ""))
            return eid if eid else None
    return None
