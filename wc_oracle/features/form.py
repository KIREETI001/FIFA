from __future__ import annotations
import pandas as pd
import numpy as np
from datetime import date


def team_form(history: pd.DataFrame, team: str, as_of: date, n: int = 5) -> dict:
    """Compute form stats for a team using only matches with date < as_of."""
    mask = (
        ((history["home_team"] == team) | (history["away_team"] == team))
        & (history["date"] < as_of)
    )
    matches = history[mask].sort_values("date")

    if matches.empty:
        return {
            "ppg": 1.0,
            "gf_avg": 1.2,
            "ga_avg": 1.2,
            "form_pts": 1.0,
            "rest_days": 30,
            "matches_played": 0,
        }

    pts_list = []
    gf_list = []
    ga_list = []

    for row in matches.itertuples(index=False):
        is_home = row.home_team == team
        if is_home:
            gf, ga = int(row.home_score), int(row.away_score)
        else:
            gf, ga = int(row.away_score), int(row.home_score)
        if gf > ga:
            pts = 3
        elif gf == ga:
            pts = 1
        else:
            pts = 0
        pts_list.append(pts)
        gf_list.append(gf)
        ga_list.append(ga)

    ppg = sum(pts_list) / len(pts_list)
    gf_avg = sum(gf_list) / len(gf_list)
    ga_avg = sum(ga_list) / len(ga_list)

    # EWMA over last n matches
    recent = pts_list[-n:]
    if len(recent) == 1:
        form_pts = float(recent[0])
    else:
        weights = np.array([0.5 ** (len(recent) - 1 - i) for i in range(len(recent))])
        weights /= weights.sum()
        form_pts = float(np.dot(weights, recent))

    # Rest days since last match, capped at 60
    last_match_date = matches["date"].iloc[-1]
    rest = min((as_of - last_match_date).days, 60)

    return {
        "ppg": ppg,
        "gf_avg": gf_avg,
        "ga_avg": ga_avg,
        "form_pts": form_pts,
        "rest_days": rest,
        "matches_played": len(matches),
    }


def form_features(history: pd.DataFrame, home: str, away: str, as_of: date, n: int = 5) -> dict:
    """Return home-away differentials for form features."""
    hf = team_form(history, home, as_of, n)
    af = team_form(history, away, as_of, n)
    return {
        "ppg_diff": hf["ppg"] - af["ppg"],
        "gf_diff": hf["gf_avg"] - af["gf_avg"],
        "ga_diff": hf["ga_avg"] - af["ga_avg"],
        "form_diff": hf["form_pts"] - af["form_pts"],
        "rest_diff": hf["rest_days"] - af["rest_days"],
    }
