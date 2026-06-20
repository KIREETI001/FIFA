"""World Cup Oracle — prediction pipeline.

Generates predictions for the already-played WC2026 matches using a model
FROZEN before the tournament (leak-free: trained only on data before
2026-06-11), scores them against actual results, and exports the rows for
loading into Supabase (the dashboard reads from there).

Usage:
    python run_pipeline.py            # writes data/predictions_export.json
    python run_pipeline.py --print    # also prints a summary table

Design notes:
- Uses a single frozen fit (fast) rather than per-matchday walk-forward.
  Every WC2026 match is after the freeze date, so this is leak-free.
- match_id is a stable slug so re-runs upsert cleanly.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from wc_oracle.data.sources import fetch_international_results
from wc_oracle.data.loader import load_matches
from wc_oracle.data.worldcup import wc2026_matches, host_advantage_flag
from wc_oracle.data.fixtures import fetch_upcoming
from wc_oracle.ratings.elo import fit_elo
from wc_oracle.models.dixon_coles import DixonColesModel
from wc_oracle.models.blend import HybridPredictor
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
    """Predict UPCOMING (not-yet-played) WC2026 fixtures from the ESPN schedule.

    Uses a model fit on ALL available data (most recent). Returns matches
    (status 'scheduled', no goals) + predictions (no results). Best-effort:
    returns empty if the fixture feed is unavailable.
    """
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

    now_ts = datetime.now(timezone.utc).isoformat()  # this run's timestamp (varies each run)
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
            "run_date": fx["date"],  # stable key per match -> updates in place each run
            "p_home": round(pred.p_home, 4), "p_draw": round(pred.p_draw, 4),
            "p_away": round(pred.p_away, 4), "predicted_outcome": pred.argmax(),
            "updated_at": now_ts,  # re-predicted every run, so this advances
        })
    return {"matches": matches, "predictions": predictions}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="data/raw")
    ap.add_argument("--out", default="data/predictions_export.json")
    ap.add_argument("--print", action="store_true", dest="do_print")
    ap.add_argument("--no-upcoming", action="store_true", help="skip upcoming-fixture predictions")
    ap.add_argument("--days", type=int, default=10, help="days ahead to fetch fixtures")
    args = ap.parse_args()

    df = load_matches(fetch_international_results(args.cache_dir))
    predictor = build_predictor(df)
    out = predict_played(df, predictor)

    if not args.no_upcoming:
        try:
            up = predict_upcoming(df, days_ahead=args.days)
            out["matches"] += up["matches"]
            out["predictions"] += up["predictions"]
            print(f"  + {len(up['predictions'])} upcoming fixtures predicted")
        except Exception as e:  # noqa: BLE001 - best-effort feed
            print(f"  (upcoming fixtures skipped: {e})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Push-button automation: if the service key is present (GitHub Actions),
    # upsert straight to Supabase so the dashboard refreshes itself.
    if os.environ.get("SUPABASE_SERVICE_KEY"):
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
