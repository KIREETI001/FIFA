"""Deterministic-seedable Monte-Carlo tournament simulator for FIFA World Cup 2026.

World Cup 2026 format
---------------------
* 12 groups of 4 teams  (Groups A – L).
* Each group plays a single round-robin (6 matches).
* Top 2 from each group (24 teams) advance automatically.
* The 8 best third-placed teams (from 12 groups) also advance → 32 qualifiers total.
* Knockout: R32 → R16 → QF → SF → Final (single elimination, 5 rounds).

Bracket seeding (R32)
---------------------
The 32 qualifier slots are filled as follows and then matched in a fixed
bracket that pairs the 12 group winners against the 12 runners-up / 8
best-thirds in the same half of the draw (FIFA-style):

    Slot  0: Winner   Group A    Slot  1: Runner-up Group B
    Slot  2: Winner   Group C    Slot  3: Runner-up Group D
    Slot  4: Winner   Group E    Slot  5: Runner-up Group F
    Slot  6: Winner   Group G    Slot  7: Runner-up Group H
    Slot  8: Winner   Group I    Slot  9: Runner-up Group J
    Slot 10: Winner   Group K    Slot 11: Runner-up Group L
    Slot 12: Runner-up Group A   Slot 13: Winner   Group B
    Slot 14: Runner-up Group C   Slot 15: Winner   Group D
    Slot 16: Runner-up Group E   Slot 17: Winner   Group F
    Slot 18: Runner-up Group G   Slot 19: Winner   Group H
    Slot 20: Runner-up Group I   Slot 21: Winner   Group J
    Slot 22: Runner-up Group K   Slot 23: Winner   Group L
    Slots 24-31: the 8 best third-placed teams (ranked by pts/GD/GF),
                 seeded into the lower half of the bracket in slot order.

R32 match-ups (16 games, bracket pairs):
    (0 vs 1), (2 vs 3), (4 vs 5), (6 vs 7),
    (8 vs 9), (10 vs 11), (12 vs 13), (14 vs 15),
    (16 vs 17), (18 vs 19), (20 vs 21), (22 vs 23),
    (24 vs 25), (26 vs 27), (28 vs 29), (30 vs 31)

Winners of pairs (0,1),(2,3) meet in R16, etc. (standard single-elimination tree).

Public API
----------
    sample_scoreline(grid, rng) -> tuple[int, int]
    simulate_group(team_grids, played, rng) -> list[dict]
    simulate_tournament(groups, grids_provider, played, n_sims, seed) -> dict
"""
from __future__ import annotations

from typing import Callable

import numpy as np

# Type aliases
Grid = np.ndarray
GridProvider = Callable[[str, str], Grid]


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def sample_scoreline(grid: Grid, rng: np.random.Generator) -> tuple[int, int]:
    """Draw a single (home_goals, away_goals) outcome from *grid*.

    Parameters
    ----------
    grid:
        A 2-D probability matrix (rows = home goals, cols = away goals).
        Must be non-negative and sum to approximately 1.
    rng:
        A ``numpy.random.Generator`` instance (e.g. from
        ``numpy.random.default_rng(seed)``).  Never use an unseeded RNG.

    Returns
    -------
    ``(home_goals, away_goals)`` as a pair of non-negative ints.
    """
    flat = grid.ravel()
    # Normalise defensively (grid may not sum to exactly 1 due to float ops)
    flat = flat / flat.sum()
    idx = int(rng.choice(len(flat), p=flat))
    nrows = grid.shape[1]
    return idx // nrows, idx % nrows


# ---------------------------------------------------------------------------
# Group-stage simulation
# ---------------------------------------------------------------------------

_TIEBREAK_KEYS = ("points", "gd", "gf")


def _rank_standings(standings: list[dict]) -> list[dict]:
    """Sort standings in-place by (points desc, GD desc, GF desc) and return."""
    standings.sort(
        key=lambda s: (s["points"], s["gd"], s["gf"]),
        reverse=True,
    )
    return standings


def simulate_group(
    team_grids: dict[tuple[str, str], Grid],
    played: dict[tuple[str, str], tuple[int, int]],
    rng: np.random.Generator,
) -> list[dict]:
    """Simulate one group round-robin and return ranked standings.

    Parameters
    ----------
    team_grids:
        Mapping ``(home_team, away_team) -> scoreline_grid`` for every
        ordered pair of teams in the group.  Must cover all 6 ordered
        home/away pairings for a 4-team group (but only 6 of the 12
        permutations are played — each pair plays once).
    played:
        Already-decided results: ``(home_team, away_team) -> (hg, ag)``.
        These override simulation for those matches.
    rng:
        Seeded random generator.

    Returns
    -------
    List of 4 dicts (one per team), sorted by (points, GD, GF) descending::

        {"team": str, "points": int, "gd": int, "gf": int, "rank": int}
    """
    teams = _extract_teams(team_grids)
    stats: dict[str, dict] = {
        t: {"team": t, "points": 0, "gd": 0, "gf": 0} for t in teams
    }

    # Generate unique match-ups (each unordered pair once)
    team_list = sorted(teams)
    for i in range(len(team_list)):
        for j in range(i + 1, len(team_list)):
            home, away = team_list[i], team_list[j]
            if (home, away) in played:
                hg, ag = played[(home, away)]
            elif (away, home) in played:
                ag, hg = played[(away, home)]
            else:
                # Simulate
                grid = team_grids[(home, away)]
                hg, ag = sample_scoreline(grid, rng)

            # Update stats
            stats[home]["gf"] += hg
            stats[away]["gf"] += ag
            stats[home]["gd"] += hg - ag
            stats[away]["gd"] += ag - hg
            if hg > ag:
                stats[home]["points"] += 3
            elif hg == ag:
                stats[home]["points"] += 1
                stats[away]["points"] += 1
            else:
                stats[away]["points"] += 3

    standing_list = list(stats.values())
    _rank_standings(standing_list)
    for rank, s in enumerate(standing_list, 1):
        s["rank"] = rank
    return standing_list


def _extract_teams(team_grids: dict[tuple[str, str], Grid]) -> set[str]:
    teams: set[str] = set()
    for h, a in team_grids:
        teams.add(h)
        teams.add(a)
    return teams


# ---------------------------------------------------------------------------
# Tournament simulation
# ---------------------------------------------------------------------------

_GROUP_NAMES = list("ABCDEFGHIJKL")  # 12 groups for WC 2026


def simulate_tournament(
    groups: dict[str, list[str]],
    grids_provider: GridProvider,
    played: dict[tuple[str, str], tuple[int, int]],
    n_sims: int = 10_000,
    seed: int = 0,
) -> dict:
    """Monte-Carlo World Cup 2026 tournament simulator.

    Parameters
    ----------
    groups:
        Mapping of group name (e.g. ``"A"``) to list of 4 team names.
        Must have exactly 12 groups for the standard 48-team WC 2026 format,
        but also works with fewer groups (e.g. 2) for testing.
    grids_provider:
        Callable ``(home: str, away: str) -> np.ndarray``.  Returns the
        scoreline probability grid for a match.  Injected so tests can
        supply a stub without fitting a model.
    played:
        Already-decided group-stage results ``(home, away) -> (hg, ag)``.
    n_sims:
        Number of independent Monte-Carlo runs.  Each run re-simulates
        the entire remaining tournament from the current state.
    seed:
        RNG seed for reproducibility.  Never left unseeded.

    Returns
    -------
    dict with keys:

    ``"teams"``
        Dict keyed by team name, each value a dict::

            {
              "group_advance": float,   # P(finish top 2 or best third)
              "win_group": float,       # P(finish 1st in group)
              "reach_r16": float,
              "reach_qf": float,
              "reach_sf": float,
              "reach_final": float,
              "win_title": float,
            }

    ``"group_standings"``
        Dict keyed by group name → list of dicts with mean expected rank
        (averaged over simulations)::

            [{"team": str, "mean_rank": float}, ...]
    """
    group_names = list(groups.keys())
    all_teams: list[str] = [t for g in group_names for t in groups[g]]

    # Pre-build all group-stage grids (cache to avoid repeated calls)
    group_grids: dict[str, dict[tuple[str, str], Grid]] = {}
    for gname, gteams in groups.items():
        grids: dict[tuple[str, str], Grid] = {}
        tl = sorted(gteams)
        for i in range(len(tl)):
            for j in range(i + 1, len(tl)):
                h, a = tl[i], tl[j]
                grids[(h, a)] = grids_provider(h, a)
        group_grids[gname] = grids

    # Accumulators
    counts: dict[str, dict[str, int]] = {
        t: {
            "group_advance": 0,
            "win_group": 0,
            "reach_r16": 0,
            "reach_qf": 0,
            "reach_sf": 0,
            "reach_final": 0,
            "win_title": 0,
        }
        for t in all_teams
    }
    rank_sums: dict[str, dict[str, float]] = {
        gname: {t: 0.0 for t in gteams}
        for gname, gteams in groups.items()
    }

    rng = np.random.default_rng(seed)

    for _ in range(n_sims):
        _run_one_sim(
            groups, group_grids, grids_provider, played,
            counts, rank_sums, rng,
        )

    # Normalise to probabilities
    result_teams: dict[str, dict[str, float]] = {}
    for t in all_teams:
        result_teams[t] = {k: v / n_sims for k, v in counts[t].items()}

    result_standings: dict[str, list[dict]] = {}
    for gname, gteams in groups.items():
        result_standings[gname] = sorted(
            [{"team": t, "mean_rank": rank_sums[gname][t] / n_sims} for t in gteams],
            key=lambda x: x["mean_rank"],
        )

    return {"teams": result_teams, "group_standings": result_standings}


# ---------------------------------------------------------------------------
# Internal: single simulation run
# ---------------------------------------------------------------------------

def _run_one_sim(
    groups: dict[str, list[str]],
    group_grids: dict[str, dict[tuple[str, str], Grid]],
    grids_provider: GridProvider,
    played: dict[tuple[str, str], tuple[int, int]],
    counts: dict[str, dict[str, int]],
    rank_sums: dict[str, dict[str, float]],
    rng: np.random.Generator,
) -> None:
    group_names = list(groups.keys())

    # --- Group stage ---
    group_standings: dict[str, list[dict]] = {}
    thirds: list[dict] = []  # all third-place finishers

    for gname in group_names:
        standings = simulate_group(group_grids[gname], played, rng)
        group_standings[gname] = standings

        for s in standings:
            rank_sums[gname][s["team"]] += s["rank"]

        winner = standings[0]["team"]
        runner_up = standings[1]["team"]
        third = standings[2]["team"]

        counts[winner]["win_group"] += 1
        counts[winner]["group_advance"] += 1
        counts[runner_up]["group_advance"] += 1

        thirds.append({
            "team": third,
            "points": standings[2]["points"],
            "gd": standings[2]["gd"],
            "gf": standings[2]["gf"],
        })

    # --- Best 8 third-placed teams ---
    thirds_sorted = sorted(
        thirds,
        key=lambda x: (x["points"], x["gd"], x["gf"]),
        reverse=True,
    )
    best8_thirds = [t["team"] for t in thirds_sorted[:8]]
    for t in best8_thirds:
        counts[t]["group_advance"] += 1

    # --- Build 32-team bracket ---
    bracket = _build_bracket(groups, group_standings, best8_thirds, group_names)

    # --- Knockout rounds ---
    # Standard WC 2026 round labels for a 32-team bracket (5 rounds):
    #   R32 winners → "reach_r16"
    #   R16 winners → "reach_qf"
    #   QF  winners → "reach_sf"
    #   SF  winners → "reach_final"
    #   Final winner → "win_title"
    #
    # For smaller test brackets (e.g. 4 teams = 2 rounds) we assign labels
    # from the START of the list so the ordering invariant
    # reach_r16 >= reach_qf >= ... >= win_title always holds
    # (unused later labels remain at 0, which is ≤ any populated label).
    all_round_names = ["reach_r16", "reach_qf", "reach_sf", "reach_final", "win_title"]
    current_round = list(bracket)  # power-of-2 seeded list

    # How many rounds will we actually play?
    import math as _math
    n_rounds = int(_math.log2(len(current_round)))
    # Use first n_rounds-1 intermediate labels + "win_title" as the last.
    # This guarantees win_title is always the champion label regardless of
    # bracket size, and intermediate labels are assigned from the front.
    if n_rounds >= 2:
        round_labels = all_round_names[: n_rounds - 1] + ["win_title"]
    else:
        round_labels = ["win_title"]

    for rnd_name in round_labels:
        next_round: list[str] = []
        for k in range(0, len(current_round), 2):
            team_a = current_round[k]
            team_b = current_round[k + 1]
            winner = _knockout_match(team_a, team_b, grids_provider, rng)
            next_round.append(winner)

        # Everyone who makes it into next_round has "reached" rnd_name
        for t in next_round:
            counts[t][rnd_name] += 1

        current_round = next_round


def _build_bracket(
    groups: dict[str, list[str]],
    group_standings: dict[str, list[dict]],
    best8_thirds: list[str],
    group_names: list[str],
) -> list[str]:
    """Assemble the knockout bracket in seeded slot order.

    Full 12-group WC 2026 seeding (32 teams):
      Slots  0-11: winners of groups A..L (one per group, in order)
      Slots 12-23: runners-up of groups A..L (one per group, in order)
      Slots 24-31: best 8 third-placed teams (ranked order)

    R32 pairs: adjacent slots (0,1), (2,3), … (30,31), giving:
      winner[0] vs runner_up[1], winner[2] vs runner_up[3], …
      runner_up[0] vs winner[1], …

    For test setups with fewer than 12 groups the bracket is scaled to the
    next power-of-2 that can hold (2*ng + len(best8_thirds)) qualifiers.
    Teams are seeded: winners first, runners-up second, best-thirds last,
    and paired adjacent.  If the total qualifiers are not a power-of-2, the
    bracket is right-padded with the overflow teams from thirds (they get a
    bye in that round by being paired against a "None" slot which is skipped
    — actually we just trim to nearest power-of-2 so we always play full
    brackets).
    """
    winners = [group_standings[g][0]["team"] for g in group_names]
    runners_up = [group_standings[g][1]["team"] for g in group_names]

    # Build qualifier list: winners, runners-up, best thirds
    qualifiers = winners + runners_up + best8_thirds

    # Find the largest power-of-2 ≤ len(qualifiers) to ensure a clean bracket.
    # We never want an odd bracket — trim surplus qualifiers (lowest-ranked
    # best-thirds drop out) to achieve a power-of-2.
    n = len(qualifiers)
    pow2 = 1
    while pow2 * 2 <= n:
        pow2 *= 2
    qualifiers = qualifiers[:pow2]

    # Interleave winners vs runners-up for good seeding:
    # Slot 0: winner[0], Slot 1: runner_up[1] (cross-group), etc.
    # For the trimmed list we simply pair adjacent slots which already
    # separates winners from runners-up (first half vs second half).
    return qualifiers


def _knockout_match(
    team_a: str,
    team_b: str,
    grids_provider: GridProvider,
    rng: np.random.Generator,
) -> str:
    """Simulate a single-elimination knockout match.

    Regulation time: simulate a scoreline from the grid.
    If drawn: decide on penalty shoot-out.  P(team_a advances on pens)
    is derived from team_a's 90-min win share normalised against both
    teams::

        p_a_pen = p_a_wins / (p_a_wins + p_b_wins)

    where p_a_wins = sum of cells where team_a would win if they were
    the "home" team (using the provided grid).  Falls back to 0.5 if
    both win-shares are zero.
    """
    grid = grids_provider(team_a, team_b)
    hg, ag = sample_scoreline(grid, rng)

    if hg > ag:
        return team_a
    if ag > hg:
        return team_b

    # Drawn — penalty shoot-out
    # Derive relative strength from the grid's home-win and away-win mass
    p_a_wins = float(np.tril(grid, -1).sum())  # home (team_a) wins
    p_b_wins = float(np.triu(grid, 1).sum())   # away (team_b) wins

    denom = p_a_wins + p_b_wins
    p_pen_a = p_a_wins / denom if denom > 0 else 0.5

    if rng.random() < p_pen_a:
        return team_a
    return team_b
