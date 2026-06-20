"""Write predictions to Supabase (used by the automated daily job).

Reads SUPABASE_URL + SUPABASE_SERVICE_KEY from the environment. The service
key bypasses RLS, so this runs server-side only (GitHub Actions secret) —
never in the browser. Writes are idempotent upserts so re-runs are safe.
"""
from __future__ import annotations

import os
from typing import Any


def get_client():
    """Build a supabase-py client from env vars. Raises if missing."""
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_KEY")
    if not url or not key:
        raise RuntimeError(
            "SUPABASE_URL and SUPABASE_SERVICE_KEY environment variables are required"
        )
    from supabase import create_client  # imported lazily so tests can inject a fake

    return create_client(url, key)


def upsert_matches(client: Any, rows: list[dict]) -> None:
    if rows:
        client.table("wco_matches").upsert(rows, on_conflict="match_id").execute()


def upsert_predictions(client: Any, rows: list[dict]) -> None:
    if rows:
        client.table("wco_predictions").upsert(
            rows, on_conflict="match_id,model_version,run_date"
        ).execute()


def upsert_results(client: Any, rows: list[dict]) -> None:
    if rows:
        client.table("wco_prediction_results").upsert(
            rows, on_conflict="prediction_id"
        ).execute()


def write_all(client: Any, data: dict) -> dict:
    """Upsert matches + predictions, resolve prediction ids, upsert results.

    `data` is the run_pipeline export dict: {matches, predictions, results}.
    Returns a small summary dict of counts written.
    """
    upsert_matches(client, data.get("matches", []))
    upsert_predictions(client, data.get("predictions", []))

    preds = data.get("predictions", [])
    results = data.get("results", [])
    written_results = 0
    if preds and results:
        mv = preds[0]["model_version"]
        rd = preds[0]["run_date"]
        resp = (
            client.table("wco_predictions")
            .select("id,match_id")
            .eq("model_version", mv)
            .eq("run_date", rd)
            .execute()
        )
        idmap = {r["match_id"]: r["id"] for r in (resp.data or [])}
        result_rows = []
        for r in results:
            pid = idmap.get(r["match_id"])
            if pid is None:
                continue
            row = {"prediction_id": pid, **r}
            result_rows.append(row)
        upsert_results(client, result_rows)
        written_results = len(result_rows)

    return {
        "matches": len(data.get("matches", [])),
        "predictions": len(preds),
        "results": written_results,
    }


def upsert_match_detail(client: Any, rows: list[dict]) -> None:
    """Upsert into wco_match_detail (PK: match_id)."""
    if rows:
        client.table("wco_match_detail").upsert(rows, on_conflict="match_id").execute()


def upsert_sim_team(client: Any, rows: list[dict]) -> None:
    """Upsert into wco_sim_team (PK: team, run_date)."""
    if rows:
        client.table("wco_sim_team").upsert(rows, on_conflict="team,run_date").execute()


def upsert_elo_history(client: Any, rows: list[dict]) -> None:
    """Upsert into wco_elo_history (PK: team, match_date)."""
    if rows:
        client.table("wco_elo_history").upsert(rows, on_conflict="team,match_date").execute()


def upsert_features(client: Any, rows: list[dict]) -> None:
    """Upsert into wco_features (PK: match_id, feature_set)."""
    if rows:
        client.table("wco_features").upsert(rows, on_conflict="match_id,feature_set").execute()


def reset_all(client: Any) -> None:
    """Delete all rows from the WC2026 tables in FK-safe order (used by --reset).

    Lets a clean repopulate remove any stale/duplicate rows from earlier loads.
    """
    tables = [
        ("wco_prediction_results", "match_id"),
        ("wco_predictions", "match_id"),
        ("wco_match_detail", "match_id"),
        ("wco_features", "match_id"),
        ("wco_matches", "match_id"),
        ("wco_sim_team", "team"),
        ("wco_elo_history", "team"),
    ]
    for table, col in tables:
        client.table(table).delete().neq(col, "___never_matches___").execute()
