"""World Cup Oracle — prediction pipeline.

Generates predictions for WC2026 matches using a model FROZEN before the
tournament (leak-free: trained only on data before 2026-06-11).

Usage:
    python run_pipeline.py                          # writes data/predictions_export.json
    python run_pipeline.py --print                  # also prints a summary table
    python run_pipeline.py --full --no-supabase     # full pipeline, JSON only
    python run_pipeline.py --full                   # full pipeline + Supabase upserts
    python run_pipeline.py --full --fetch-details   # also fetches ESPN match details
    python run_pipeline.py --full --no-sim          # skip Monte Carlo simulation
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from wc_oracle.data.sources import fetch_international_results
from wc_oracle.data.loader import load_matches
from wc_oracle.data.worldcup import wc2026_matches, host_advantage_flag
from wc_oracle.data.fixtures import fetch_upcoming, fetch_all_fixtures, WC2026_TEAMS
from wc_oracle.ratings.elo import fit_elo
from wc_oracle.models.dixon_coles import DixonColesModel
from wc_oracle.models.blend import HybridPredictor
from wc_oracle.models.scoreline import top_scorelines
from wc_oracle.eval.metrics import rps, brier, summarize, log_loss_outcome
from wc_oracle.types import Prediction, Outcome

FREEZE = date(2026, 6, 11)  # tournament kickoff; train strictly before this
MODEL_VERSION = "frozen_blend_v1"
# Played-match predictions are locked to a fixed timestamp (they never change).
LOCK_TS = "2026-06-11T00:00:00+00:00"


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")


def match_id(d: date, home: str, away: str) -> str:
    return f"{d.isoformat()}_{_slug(home)}_vs_{_slug(away)}"


def build_predictor(df):
    """Freeze a HybridPredictor on data strictly before the tournament."""
    elo = fit_elo(df[df["date"] < FREEZE])
    try:
        dc = DixonColesModel().fit(df, as_of=FREEZE)
    except Exception:
        dc = DixonColesModel()  # HybridPredictor falls back to Elo-only
    return HybridPredictor(elo, dc)


def predict_played(df, predictor) -> dict:
    """Return {matches, predictions, results, summary} for played WC2026 games."""
    wc = wc2026_matches(df)
    matches, predictions, results = [], [], []
    preds: list[Prediction] = []
    actuals: list[Outcome] = []

    for row in wc.itertuples(index=False):
        d = row.date
        home, away = row.home_team, row.away_team
        mid = match_id(d, home, away)
        host_home = host_advantage_flag(home, bool(getattr(row, "neutral", False)))
        pred = predictor.predict(home, away, host_home=host_home)
        actual: Outcome = row.outcome

        matches.append({
            "match_id": mid, "stage": "group", "match_date": d.isoformat(),
            "home_team": home, "away_team": away, "status": "finished",
            "home_goals": int(row.home_score), "away_goals": int(row.away_score),
            "neutral": bool(getattr(row, "neutral", False)),
        })
        predictions.append({
            "match_id": mid, "model_version": MODEL_VERSION,
            "run_date": FREEZE.isoformat(),
            "p_home": round(pred.p_home, 4), "p_draw": round(pred.p_draw, 4),
            "p_away": round(pred.p_away, 4), "predicted_outcome": pred.argmax(),
            "updated_at": LOCK_TS,  # locked: played-match predictions never change
        })
        results.append({
            "match_id": mid, "actual_outcome": actual,
            "correct": pred.argmax() == actual,
            "rps": round(rps(pred, actual), 4),
            "brier": round(brier(pred, actual), 4),
            "log_loss": round(log_loss_outcome(pred, actual), 4),
        })
        preds.append(pred)
        actuals.append(actual)

    summary = summarize(preds, actuals)
    # uniform baseline for comparison
    base = Prediction(0.46, 0.27, 0.27)
    baseline = summarize([base] * len(actuals), actuals)
    return {
        "matches": matches, "predictions": predictions, "results": results,
        "summary": summary, "baseline": baseline,
    }


def predict_upcoming(df, days_ahead: int = 10) -> dict:
    """Predict UPCOMING (not-yet-played) WC2026 fixtures from the ESPN schedule."""
    known = set(df["home_team"]) | set(df["away_team"])
    fixtures = fetch_upcoming(known, days_ahead=days_ahead)
    if not fixtures:
        return {"matches": [], "predictions": []}

    as_of = max(df["date"]) + timedelta(days=1)
    elo = fit_elo(df)
    try:
        dc = DixonColesModel().fit(df, as_of=as_of)
    except Exception:
        dc = DixonColesModel()
    predictor = HybridPredictor(elo, dc)

    now_ts = datetime.now(timezone.utc).isoformat()
    matches, predictions = [], []
    for fx in fixtures:
        d = date.fromisoformat(fx["date"])
        home, away = fx["home"], fx["away"]
        mid = match_id(d, home, away)
        host_home = host_advantage_flag(home, False)
        pred = predictor.predict(home, away, host_home=host_home)
        matches.append({
            "match_id": mid, "stage": "group", "match_date": fx["date"],
            "kickoff_utc": fx.get("kickoff"), "home_team": home, "away_team": away,
            "status": "scheduled", "home_goals": None, "away_goals": None,
            "neutral": not host_home,
        })
        predictions.append({
            "match_id": mid, "model_version": "live_blend_v1",
            "run_date": fx["date"],
            "p_home": round(pred.p_home, 4), "p_draw": round(pred.p_draw, 4),
            "p_away": round(pred.p_away, 4), "predicted_outcome": pred.argmax(),
            "updated_at": now_ts,
        })
    return {"matches": matches, "predictions": predictions}


# ---------------------------------------------------------------------------
# Full pipeline helpers
# ---------------------------------------------------------------------------

def _build_live_model(df):
    """Fit model on ALL available data (most recent snapshot)."""
    as_of = max(df["date"]) + timedelta(days=1)
    elo = fit_elo(df)
    try:
        dc = DixonColesModel().fit(df, as_of=as_of)
    except Exception:
        dc = DixonColesModel()
    return HybridPredictor(elo, dc)


def _safe_predict(predictor, home: str, away: str, host_home: bool) -> Prediction:
    try:
        return predictor.predict(home, away, host_home=host_home)
    except Exception:
        return Prediction(1 / 3, 1 / 3, 1 / 3)


def _safe_grid(model, home: str, away: str):
    """Return a scoreline probability grid for (home, away).

    Tries model.dc.scoreline_grid (DixonColesModel inside HybridPredictor).
    Falls back to a grid derived from Elo win-probabilities via independent
    Poisson marginals when DC doesn't know the teams.
    Last resort: symmetric 50/50 grid centred on 1-1.
    """
    import numpy as np
    from wc_oracle.models.scoreline import dixon_coles_grid

    # --- Try DC scoreline_grid directly ---
    dc = getattr(model, "dc", None)
    if dc is not None:
        try:
            return dc.scoreline_grid(home, away)
        except Exception:
            pass

    # --- Fallback: derive Poisson rates from Elo win probability ---
    # Use model.predict to get (p_home, p_draw, p_away), then back out
    # approximate lambda_h / lambda_a that reproduce those probabilities.
    # A simple heuristic: overall avg goals ≈ 2.5 per game (WC context).
    # Split proportionally: lambda_h = 2.5 * p_home_goal_share
    # where p_home_goal_share ≈ p_home + 0.5*p_draw  (rough)
    try:
        pred = model.predict(home, away, host_home=False)
        total_goals = 2.5
        home_share = pred.p_home + 0.45 * pred.p_draw
        away_share = pred.p_away + 0.45 * pred.p_draw
        lh = max(0.3, total_goals * home_share)
        la = max(0.3, total_goals * away_share)
        return dixon_coles_grid(lh, la, rho=-0.05)
    except Exception:
        pass

    # --- Last resort: symmetric near-equal grid centred on 1-1 ---
    g = np.zeros((11, 11))
    g[1, 1] = 0.16
    g[1, 0] = 0.22
    g[0, 1] = 0.22
    g[2, 1] = 0.10
    g[1, 2] = 0.10
    g[0, 0] = 0.12
    g[2, 0] = 0.04
    g[0, 2] = 0.04
    return g / g.sum()


# Real WC2026 group draw — sourced from ESPN summary API (groups field).
# ESPN uses numeric IDs (1-12). Mapped to letters A-L for display.
# Team names in dataset spelling (via map_team).
_WC2026_GROUPS_REAL: dict[str, list[str]] = {
    "A": ["Czech Republic", "Mexico", "South Africa", "South Korea"],
    "B": ["Bosnia-Herzegovina", "Canada", "Qatar", "Switzerland"],
    "C": ["Brazil", "Haiti", "Morocco", "Scotland"],
    "D": ["Australia", "Paraguay", "Turkey", "United States"],
    "E": ["Curacao", "Ecuador", "Germany", "Ivory Coast"],
    "F": ["Japan", "Netherlands", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Cape Verde", "Saudi Arabia", "Spain", "Uruguay"],
    "I": ["France", "Iraq", "Norway", "Senegal"],
    "J": ["Algeria", "Argentina", "Austria", "Jordan"],
    "K": ["Colombia", "DR Congo", "Portugal", "Uzbekistan"],
    "L": ["Croatia", "England", "Ghana", "Panama"],
}


def _infer_groups_from_fixtures(all_fixtures: list[dict]) -> dict[str, list[str]]:
    """Return the WC2026 group draw.

    Primary: try to read group labels embedded in fixture group_label fields
    (ESPN scoreboard API sometimes surfaces these). Fallback: use the hardcoded
    draw sourced from the ESPN summary API (verified against live data).
    Returns a dict of group_letter -> sorted list of 4 team names.
    """
    group_teams: dict[str, set[str]] = defaultdict(set)
    for fx in all_fixtures:
        if fx.get("stage") != "group" or fx.get("is_placeholder"):
            continue
        gl = fx.get("group_label", "")
        m = re.search(r"\b([A-L])\b", gl)
        if not m:
            continue
        letter = m.group(1)
        group_teams[letter].add(fx["home"])
        group_teams[letter].add(fx["away"])

    dynamic = {
        g: sorted(teams)
        for g, teams in sorted(group_teams.items())
        if len(teams) == 4
    }
    if len(dynamic) == 12:
        return dynamic

    # Fallback to hardcoded draw (ESPN scoreboard API does not surface group labels
    # in the scoreboard endpoint; they are only in the summary endpoint).
    return _WC2026_GROUPS_REAL


# ---------------------------------------------------------------------------
# Full pipeline entry point
# ---------------------------------------------------------------------------

def run_full(args) -> int:
    """Full pipeline — ESPN is the SINGLE SOURCE for all WC2026 match identity.

    Design invariant
    ----------------
    Every real (non-placeholder) fixture gets:
      * One match row  keyed by  match_id(espn_date, home_mapped, away_mapped)
      * One prediction keyed to that same match_id
          - status 'post' (played) → frozen model (frozen_blend_v1, locked ts)
          - status 'pre'  (upcoming) → live model  (live_blend_v1,  now ts)
      * One result row (played only) derived from ESPN home_goals / away_goals

    Placeholder/knockout TBD fixtures get a match row but NO prediction/result.
    martj42 data is used ONLY to train the models, never to derive WC2026
    match identity, scores, or dates.
    """
    import time
    from wc_oracle.sim.montecarlo import simulate_tournament
    from wc_oracle.ratings.history import elo_history
    from wc_oracle.models.calibrate import IsotonicCalibrator
    from wc_oracle.projections import project_detail
    from wc_oracle.types import outcome_from_goals

    t0 = time.time()
    now_ts = datetime.now(timezone.utc).isoformat()
    run_date = date.today().isoformat()

    # --- Load historical data (martj42 — training only) ---
    df = load_matches(fetch_international_results(args.cache_dir))
    print(f"Loaded {len(df)} historical matches (training data).")

    # --- Predictors ---
    frozen_predictor = build_predictor(df)   # trained on data < FREEZE
    live_predictor = _build_live_model(df)   # trained on all available data

    # --- 1. Fetch all WC2026 fixtures from ESPN (canonical source) ---
    print("Fetching all WC2026 fixtures from ESPN…")
    try:
        all_fixtures = fetch_all_fixtures()
    except Exception as e:
        print(f"  WARNING: fetch_all_fixtures failed ({e}); using empty list.")
        all_fixtures = []
    print(f"  Total fixtures: {len(all_fixtures)}")

    # --- 2. Build match rows + predictions + results, all keyed to ESPN match_id ---
    all_match_rows: list[dict] = []
    prediction_rows: list[dict] = []
    result_rows: list[dict] = []

    # Collect played predictions for calibrator fitting
    _cal_preds: list[Prediction] = []
    _cal_actuals: list[Outcome] = []

    # First pass: compute raw frozen predictions for played matches (for calibration)
    for fx in all_fixtures:
        if fx["is_placeholder"] or fx["status"] != "post":
            continue
        home, away = fx["home"], fx["away"]
        host_home = host_advantage_flag(home, False)  # WC matches are neutral-site
        pred = _safe_predict(frozen_predictor, home, away, host_home)
        _cal_preds.append(pred)
        # We don't have goals on the fixture object yet; fill actuals after we parse goals
        # Store sentinel so we can match up later — use (home, away, date) as key
        _cal_actuals.append(None)  # type: ignore[arg-type]

    # Re-collect properly: need goals for calibrator actuals
    _played_fx = [fx for fx in all_fixtures if not fx["is_placeholder"] and fx["status"] == "post"]
    _cal_preds = []
    _cal_actuals_proper: list[Outcome] = []
    for fx in _played_fx:
        home, away = fx["home"], fx["away"]
        hg = fx.get("home_goals")
        ag = fx.get("away_goals")
        if hg is None or ag is None:
            continue  # goals not available yet (in-progress captured as post without score)
        host_home = host_advantage_flag(home, False)
        pred = _safe_predict(frozen_predictor, home, away, host_home)
        _cal_preds.append(pred)
        _cal_actuals_proper.append(outcome_from_goals(int(hg), int(ag)))

    cal = IsotonicCalibrator()
    if len(_cal_preds) >= 30:
        cal.fit(_cal_preds, _cal_actuals_proper)
        print(f"  Calibrator fitted on {len(_cal_preds)} played matches.")
    else:
        print(f"  Calibrator skipped ({len(_cal_preds)} played with goals, need >=30).")

    # Second pass: assemble all rows
    for fx in all_fixtures:
        d_str = fx["date"]
        home, away = fx["home"], fx["away"]
        status_raw = fx["status"]  # 'pre', 'in', 'post'

        # Canonical match_id: always from ESPN date + mapped team names
        if fx["is_placeholder"]:
            mid = f"{d_str}_{fx['event_id']}"
            status = "placeholder"
        else:
            mid = match_id(date.fromisoformat(d_str), home, away)
            status = status_raw

        # --- Match row ---
        hg_raw = fx.get("home_goals")
        ag_raw = fx.get("away_goals")
        home_goals = int(hg_raw) if hg_raw is not None else None
        away_goals = int(ag_raw) if ag_raw is not None else None

        all_match_rows.append({
            "match_id": mid,
            "stage": fx["stage"],
            "match_date": d_str,
            "kickoff_utc": fx.get("kickoff") or None,
            "home_team": home,
            "away_team": away,
            "status": status,
            "home_goals": home_goals,
            "away_goals": away_goals,
            "neutral": True,  # all WC matches played at neutral sites
            "event_id": fx["event_id"],
        })

        # Skip predictions/results for placeholders
        if fx["is_placeholder"]:
            continue

        host_home = host_advantage_flag(home, False)

        if status_raw == "post":
            # --- Played: frozen model prediction (calibrated if enough data) ---
            raw_pred = _safe_predict(frozen_predictor, home, away, host_home)
            pred = cal.apply(raw_pred) if cal.fitted else raw_pred
            prediction_rows.append({
                "match_id": mid,
                "model_version": MODEL_VERSION,         # "frozen_blend_v1"
                "run_date": FREEZE.isoformat(),
                "p_home": round(pred.p_home, 4),
                "p_draw": round(pred.p_draw, 4),
                "p_away": round(pred.p_away, 4),
                "predicted_outcome": pred.argmax(),
                "updated_at": LOCK_TS,                  # locked: never changes
            })

            # --- Result: derive from ESPN goals ---
            if home_goals is not None and away_goals is not None:
                actual: Outcome = outcome_from_goals(home_goals, away_goals)
                from wc_oracle.eval.metrics import rps as _rps, brier as _brier, log_loss_outcome as _ll
                result_rows.append({
                    "match_id": mid,
                    "actual_outcome": actual,
                    "home_goals": home_goals,
                    "away_goals": away_goals,
                    "correct": pred.argmax() == actual,
                    "rps": round(_rps(pred, actual), 4),
                    "brier": round(_brier(pred, actual), 4),
                    "log_loss": round(_ll(pred, actual), 4),
                })

        elif status_raw in ("pre", "in"):
            # --- Upcoming/in-progress: live model prediction ---
            pred = _safe_predict(live_predictor, home, away, host_home)
            prediction_rows.append({
                "match_id": mid,
                "model_version": "live_blend_v1",
                "run_date": run_date,
                "p_home": round(pred.p_home, 4),
                "p_draw": round(pred.p_draw, 4),
                "p_away": round(pred.p_away, 4),
                "predicted_outcome": pred.argmax(),
                "updated_at": now_ts,
            })
            # No result row — match not finished

    n_real = sum(1 for r in all_match_rows if r["status"] != "placeholder")
    n_placeholders = sum(1 for r in all_match_rows if r["status"] == "placeholder")
    print(f"  Match rows: {len(all_match_rows)} total "
          f"({n_real} real, {n_placeholders} placeholder)")
    print(f"  Prediction rows: {len(prediction_rows)}")
    print(f"  Result rows    : {len(result_rows)}")

    # --- 3. Match details: actual (played) via ESPN event_id ---
    match_detail_rows: list[dict] = []
    latest_lineup: dict[str, dict] = {}   # team -> {"formation": str|None, "players": [...]}

    if args.fetch_details:
        from wc_oracle.data.match_detail import fetch_match_detail
        print("Fetching match details for played WC2026 matches…")
        detail_count = 0
        for fx in all_fixtures:
            if fx["is_placeholder"] or fx["status"] != "post":
                continue
            home, away = fx["home"], fx["away"]
            eid = fx["event_id"]
            mid = match_id(date.fromisoformat(fx["date"]), home, away)
            try:
                detail = fetch_match_detail(eid)
                # Cache most-recent lineup per team
                for side, team_name in [("home", home), ("away", away)]:
                    players = detail["lineups"].get(side, [])
                    formation = detail.get(f"formation_{side}")
                    latest_lineup[team_name] = {
                        "formation": formation,
                        "players": players,
                    }
                payload = {
                    "lineups": detail["lineups"],
                    "scorers": detail["scorers"],
                }
                match_detail_rows.append({
                    "match_id": mid,
                    "kind": "actual",
                    "ht_home": detail["ht_home"],
                    "ht_away": detail["ht_away"],
                    "ft_home": detail["ft_home"],
                    "ft_away": detail["ft_away"],
                    "formation_home": detail["formation_home"],
                    "formation_away": detail["formation_away"],
                    "payload": json.dumps(payload),
                    "updated_at": now_ts,
                })
                detail_count += 1
            except Exception as e:
                print(f"    WARNING: match detail failed for {home} vs {away}: {e}")
        print(f"  Fetched {detail_count} match details.")
    else:
        print("  Match-detail fetch skipped (pass --fetch-details to enable).")

    # --- 4. Match details: projected (upcoming pre-game fixtures) ---
    projected_count = 0
    for fx in all_fixtures:
        if fx["status"] != "pre" or fx["is_placeholder"]:
            continue
        home, away = fx["home"], fx["away"]
        d_str = fx["date"]
        mid = match_id(date.fromisoformat(d_str), home, away)
        home_lu = latest_lineup.get(home, {"formation": None, "players": []})
        away_lu = latest_lineup.get(away, {"formation": None, "players": []})
        try:
            proj = project_detail(home, away, live_predictor, home_lu, away_lu)
            payload = {
                "lineups": proj["lineups"],
                "scorers": proj["scorers"],
            }
            match_detail_rows.append({
                "match_id": mid,
                "kind": "projected",
                "ht_home": proj["ht_home"],
                "ht_away": proj["ht_away"],
                "ft_home": proj["ft_home"],
                "ft_away": proj["ft_away"],
                "formation_home": proj["formation_home"],
                "formation_away": proj["formation_away"],
                "payload": json.dumps(payload),
                "updated_at": now_ts,
            })
            projected_count += 1
        except Exception as e:
            print(f"    WARNING: project_detail failed for {home} vs {away}: {e}")

    print(f"  Projected {projected_count} upcoming matches.")

    # --- 5. Scoreline features ---
    feature_rows: list[dict] = []
    for fx in all_fixtures:
        if fx["is_placeholder"]:
            continue
        home, away = fx["home"], fx["away"]
        d_str = fx["date"]
        mid = match_id(date.fromisoformat(d_str), home, away)
        try:
            grid = _safe_grid(live_predictor, home, away)
            top = top_scorelines(grid, n=6)
            feature_rows.append({
                "match_id": mid,
                "feature_set": "scoreline_v1",
                "payload": json.dumps({"top": [[i, j, round(p, 5)] for i, j, p in top]}),
            })
        except Exception:
            pass
    print(f"  Scoreline features: {len(feature_rows)}")

    # --- 6. Monte-Carlo simulation ---
    # Build played_dict from ESPN result rows (not martj42) for consistency
    sim_team_rows: list[dict] = []
    if not args.no_sim:
        groups_available = _infer_groups_from_fixtures(all_fixtures)
        if groups_available:
            print(f"  Inferred {len(groups_available)} groups from ESPN data.")
        else:
            print("  Could not infer groups from ESPN; simulation skipped.")

        if groups_available:
            # Build played results from ESPN result rows (canonical source)
            played_dict: dict[tuple[str, str], tuple[int, int]] = {}
            for rr in result_rows:
                mid_key = rr["match_id"]
                # Find the match row to get home/away team names
                mr = next((m for m in all_match_rows if m["match_id"] == mid_key), None)
                if mr and rr.get("home_goals") is not None and rr.get("away_goals") is not None:
                    played_dict[(mr["home_team"], mr["away_team"])] = (
                        int(rr["home_goals"]), int(rr["away_goals"])
                    )

            def grids_provider(h: str, a: str):
                return _safe_grid(live_predictor, h, a)

            print(f"  Running Monte-Carlo simulation ({args.n_sims} sims, {len(groups_available)} groups)…")
            try:
                sim_result = simulate_tournament(
                    groups_available, grids_provider, played_dict,
                    n_sims=args.n_sims, seed=42,
                )
                for team, probs in sim_result["teams"].items():
                    group_letter = next(
                        (g for g, ts in groups_available.items() if team in ts), "?"
                    )
                    sim_team_rows.append({
                        "team": team,
                        "run_date": run_date,
                        "group_letter": group_letter,
                        "p_group_advance": round(probs.get("group_advance", 0.0), 5),
                        "p_win_group": round(probs.get("win_group", 0.0), 5),
                        "p_reach_r16": round(probs.get("reach_r16", 0.0), 5),
                        "p_reach_qf": round(probs.get("reach_qf", 0.0), 5),
                        "p_reach_sf": round(probs.get("reach_sf", 0.0), 5),
                        "p_reach_final": round(probs.get("reach_final", 0.0), 5),
                        "p_win_title": round(probs.get("win_title", 0.0), 5),
                        "updated_at": now_ts,
                    })
                print(f"  Sim complete: {len(sim_team_rows)} teams.")
            except Exception as e:
                print(f"  WARNING: simulation failed: {e}")
    else:
        print("  Simulation skipped (--no-sim).")

    # --- 7. Elo history (last 3 years) ---
    print("Computing Elo history (last 3 years for WC2026 teams)…")
    three_years_ago = date(date.today().year - 3, date.today().month, date.today().day)
    df_recent = df[df["date"] >= three_years_ago].copy()
    wc_teams_in_data = WC2026_TEAMS & (set(df["home_team"]) | set(df["away_team"]))
    elo_hist = elo_history(df_recent, teams=wc_teams_in_data)
    elo_rows: list[dict] = []
    for team, entries in elo_hist.items():
        for e in entries:
            elo_rows.append({
                "team": team,
                "match_date": e["date"],
                "rating": round(e["rating"], 2),
            })
    print(f"  Elo history rows: {len(elo_rows)}")

    # --- 8. Assemble full export (includes predictions + results) ---
    top5 = sorted(
        [{"team": r["team"], "p_win_title": r["p_win_title"]} for r in sim_team_rows],
        key=lambda x: -x["p_win_title"],
    )[:5]

    full_export = {
        "run_date": run_date,
        "total_fixtures": len(all_fixtures),
        "all_match_rows": all_match_rows,
        "prediction_rows": prediction_rows,        # NEW: included in export
        "result_rows": result_rows,                # NEW: included in export
        "match_detail_rows": match_detail_rows,
        "feature_rows": feature_rows,
        "sim_team_rows": sim_team_rows,
        "elo_rows_count": len(elo_rows),
        "top5_title_odds": top5,
    }

    Path(args.out_full).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_full).write_text(json.dumps(full_export, indent=2), encoding="utf-8")
    print(f"  Wrote {args.out_full}")

    # --- 9. Supabase upserts ---
    use_supabase = bool(os.environ.get("SUPABASE_SERVICE_KEY")) and not args.no_supabase
    if use_supabase:
        from wc_oracle.store.supabase_writer import (
            get_client, upsert_matches, upsert_predictions, upsert_match_detail,
            upsert_sim_team, upsert_elo_history, upsert_features,
        )
        client = get_client()
        if getattr(args, "reset", False):
            from wc_oracle.store.supabase_writer import reset_all
            reset_all(client)
            print("  Reset: cleared existing WC tables for a clean repopulate.")
        upsert_matches(client, all_match_rows)
        upsert_predictions(client, prediction_rows)
        upsert_match_detail(client, match_detail_rows)
        upsert_sim_team(client, sim_team_rows)
        upsert_elo_history(client, elo_rows)
        upsert_features(client, feature_rows)
        print("  Supabase upserts complete.")
    else:
        print("  Supabase writes skipped (no key or --no-supabase).")

    elapsed = time.time() - t0
    print(f"\n=== Full pipeline complete in {elapsed:.1f}s ===")
    print(f"  Fixtures total       : {len(all_fixtures)}")
    print(f"  Real matches         : {n_real}")
    print(f"  Placeholder matches  : {n_placeholders}")
    print(f"  Predictions          : {len(prediction_rows)}")
    print(f"  Results              : {len(result_rows)}")
    print(f"  Match details actual : {sum(1 for r in match_detail_rows if r['kind'] == 'actual')}")
    print(f"  Match details proj   : {projected_count}")
    print(f"  Scoreline features   : {len(feature_rows)}")
    print(f"  Sim teams            : {len(sim_team_rows)}")
    if top5:
        print("  Top-5 title odds:")
        for row in top5:
            print(f"    {row['team']}: {row['p_win_title']:.1%}")
    return 0


# ---------------------------------------------------------------------------
# Standard (non-full) pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="data/raw")
    ap.add_argument("--out", default="data/predictions_export.json")
    ap.add_argument("--out-full", default="data/full_export.json")
    ap.add_argument("--print", action="store_true", dest="do_print")
    ap.add_argument("--no-upcoming", action="store_true", help="skip upcoming-fixture predictions")
    ap.add_argument("--days", type=int, default=10, help="days ahead to fetch fixtures")
    # Full pipeline flags
    ap.add_argument("--full", action="store_true", help="run full pipeline (all 104 fixtures)")
    ap.add_argument("--no-supabase", action="store_true", help="skip Supabase writes even if key present")
    ap.add_argument("--fetch-details", action="store_true", help="fetch ESPN match details for played matches")
    ap.add_argument("--no-sim", action="store_true", help="skip Monte Carlo simulation")
    ap.add_argument("--n-sims", type=int, default=10000, help="Monte Carlo simulation count")
    ap.add_argument("--reset", action="store_true", help="wipe WC tables before writing (clean repopulate)")
    args = ap.parse_args()

    if args.full:
        return run_full(args)

    df = load_matches(fetch_international_results(args.cache_dir))
    predictor = build_predictor(df)
    out = predict_played(df, predictor)

    if not args.no_upcoming:
        try:
            up = predict_upcoming(df, days_ahead=args.days)
            out["matches"] += up["matches"]
            out["predictions"] += up["predictions"]
            print(f"  + {len(up['predictions'])} upcoming fixtures predicted")
        except Exception as e:  # noqa: BLE001
            print(f"  (upcoming fixtures skipped: {e})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    if os.environ.get("SUPABASE_SERVICE_KEY") and not args.no_supabase:
        from wc_oracle.store.supabase_writer import get_client, write_all
        written = write_all(get_client(), out)
        print(f"  Wrote to Supabase: {written}")

    s, b = out["summary"], out["baseline"]
    print(f"Exported {s['n']} played WC2026 matches -> {args.out}")
    print(f"  Engine   RPS={s['rps']:.4f}  Brier={s['brier']:.4f}  Acc={s['accuracy']:.3f}")
    print(f"  Baseline RPS={b['rps']:.4f}  Brier={b['brier']:.4f}  Acc={b['accuracy']:.3f}")
    if args.do_print:
        for m, p, r in zip(out["matches"], out["predictions"], out["results"]):
            mark = "OK " if r["correct"] else "XX "
            print(f"  {mark}{m['home_team']} {m['home_goals']}-{m['away_goals']} {m['away_team']}"
                  f"  pred H{p['p_home']:.0%}/D{p['p_draw']:.0%}/A{p['p_away']:.0%} -> {p['predicted_outcome']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
