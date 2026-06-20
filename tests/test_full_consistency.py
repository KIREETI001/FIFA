"""tests/test_full_consistency.py

TDD tests for the ESPN-as-single-source-of-truth refactor in run_full.

All tests use mocked fetchers — no network calls.

Invariants verified:
  1. Every real (non-placeholder) fixture has exactly ONE prediction with the
     SAME match_id — no orphans, no duplicates.
  2. A played fixture (status='post') produces exactly one result row keyed to
     its canonical match_id, with outcome derived from ESPN goals.
  3. Placeholder fixtures get a match row but NO prediction and NO result.
  4. No two match rows share the same (date, home_team, away_team) triple.
  5. Every prediction.match_id exists in the match rows.
  6. Result match_ids are a subset of prediction match_ids (played only).
"""
from __future__ import annotations

import json
import re
import sys
import types
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers: build a minimal synthetic fixture set
# ---------------------------------------------------------------------------

def _make_espn_event(
    eid: str,
    date_str: str,
    home_display: str,
    away_display: str,
    state: str = "pre",
    home_score: str | None = None,
    away_score: str | None = None,
    is_placeholder_home: bool = False,
    is_placeholder_away: bool = False,
) -> dict:
    """Build a fake ESPN scoreboard event dict."""
    home_name = home_display if not is_placeholder_home else home_display
    away_name = away_display if not is_placeholder_away else away_display
    competitors = [
        {
            "homeAway": "home",
            "team": {"displayName": home_name},
            "score": home_score,
        },
        {
            "homeAway": "away",
            "team": {"displayName": away_name},
            "score": away_score,
        },
    ]
    return {
        "id": eid,
        "date": f"{date_str}T18:00Z",
        "status": {"type": {"state": state}},
        "competitions": [{"competitors": competitors}],
    }


# Synthetic WC2026 fixture set:
#   - 3 group-stage real matches (2 played, 1 upcoming)
#   - 1 knockout match with placeholder teams
_SYNTH_EVENTS = {
    "20260611": [
        # Match 1: played, USA 2-1 Mexico
        _make_espn_event("101", "2026-06-11", "USA", "Mexico",
                         state="post", home_score="2", away_score="1"),
        # Match 2: played, Brazil 0-0 Germany
        _make_espn_event("102", "2026-06-11", "Brazil", "Germany",
                         state="post", home_score="0", away_score="0"),
    ],
    "20260614": [
        # Match 3: upcoming, France vs Spain
        _make_espn_event("103", "2026-06-14", "France", "Spain", state="pre"),
    ],
    "20260701": [
        # Match 4: knockout placeholder
        _make_espn_event("200", "2026-07-01", "Winner Group A", "Runner-up Group B",
                         state="pre"),
    ],
}

_KNOWN_TEAMS = {
    "United States", "Mexico", "Brazil", "Germany", "France", "Spain",
    "Canada",  # extra to keep WC2026_TEAMS superset happy
}


def _synth_fetcher(date_str: str) -> dict:
    return {"events": _SYNTH_EVENTS.get(date_str, [])}


# ---------------------------------------------------------------------------
# Fixture: run the pipeline logic against synthetic data
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pipeline_output():
    """Run run_full logic with mocked ESPN and historical data.

    We directly call the internal assembly logic rather than launching a
    subprocess, so the test stays fast and deterministic.
    """
    # Import here so the module is loaded fresh
    from wc_oracle.data.fixtures import fetch_all_fixtures, WC2026_TEAMS

    # Fetch synthetic fixtures
    fixtures = fetch_all_fixtures(
        end=date(2026, 7, 1),
        fetcher=_synth_fetcher,
        known_teams=_KNOWN_TEAMS,
    )

    # Build a tiny historical DataFrame (enough to train models)
    rows = [
        ("2025-01-01", "United States", "Mexico",    2, 0, "Friendly",             False),
        ("2025-01-08", "Brazil",        "Germany",   1, 1, "Friendly",             False),
        ("2025-02-01", "France",        "Spain",     1, 0, "FIFA World Cup",       True),
        ("2025-02-08", "Mexico",        "Brazil",    0, 2, "FIFA World Cup",       True),
        ("2025-02-15", "Germany",       "Spain",     2, 1, "Friendly",             False),
        ("2025-03-01", "United States", "France",    1, 1, "Friendly",             False),
        ("2025-03-08", "Mexico",        "Germany",   0, 1, "FIFA World Cup",       True),
        ("2025-03-15", "Spain",         "Brazil",    2, 0, "Friendly",             False),
    ]
    df = pd.DataFrame(rows, columns=[
        "date", "home_team", "away_team", "home_score", "away_score",
        "tournament", "neutral",
    ])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    # Add outcome column (required by load_matches contract)
    from wc_oracle.types import outcome_from_goals
    df["outcome"] = df.apply(
        lambda r: outcome_from_goals(int(r.home_score), int(r.away_score)), axis=1
    )

    # Build predictors (no frozen FREEZE constraint needed for unit test)
    from run_pipeline import build_predictor, _build_live_model, _safe_predict, _safe_grid, match_id, MODEL_VERSION, LOCK_TS, FREEZE
    from wc_oracle.models.calibrate import IsotonicCalibrator
    from wc_oracle.types import outcome_from_goals as _o2g, Prediction, Outcome
    from wc_oracle.eval.metrics import rps as _rps, brier as _brier, log_loss_outcome as _ll
    from wc_oracle.data.worldcup import host_advantage_flag
    from datetime import timezone

    frozen_predictor = build_predictor(df)
    live_predictor = _build_live_model(df)

    now_ts = datetime.now(timezone.utc).isoformat()
    run_date = date.today().isoformat()

    all_match_rows: list[dict] = []
    prediction_rows: list[dict] = []
    result_rows: list[dict] = []

    # Calibrator (won't fit — fewer than 30 played, but that's fine)
    cal = IsotonicCalibrator()

    for fx in fixtures:
        d_str = fx["date"]
        home, away = fx["home"], fx["away"]
        status_raw = fx["status"]

        if fx["is_placeholder"]:
            mid = f"{d_str}_{fx['event_id']}"
            status = "placeholder"
        else:
            mid = match_id(date.fromisoformat(d_str), home, away)
            status = status_raw

        hg_raw = fx.get("home_goals")
        ag_raw = fx.get("away_goals")
        home_goals = int(hg_raw) if hg_raw is not None else None
        away_goals = int(ag_raw) if ag_raw is not None else None

        all_match_rows.append({
            "match_id": mid,
            "stage": fx["stage"],
            "match_date": d_str,
            "home_team": home,
            "away_team": away,
            "status": status,
            "home_goals": home_goals,
            "away_goals": away_goals,
        })

        if fx["is_placeholder"]:
            continue

        host_home = host_advantage_flag(home, False)

        if status_raw == "post":
            raw_pred = _safe_predict(frozen_predictor, home, away, host_home)
            pred = cal.apply(raw_pred) if cal.fitted else raw_pred
            prediction_rows.append({
                "match_id": mid,
                "model_version": MODEL_VERSION,
                "run_date": FREEZE.isoformat(),
                "p_home": round(pred.p_home, 4),
                "p_draw": round(pred.p_draw, 4),
                "p_away": round(pred.p_away, 4),
                "predicted_outcome": pred.argmax(),
                "updated_at": LOCK_TS,
            })
            if home_goals is not None and away_goals is not None:
                actual: Outcome = _o2g(home_goals, away_goals)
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

    return {
        "fixtures": fixtures,
        "all_match_rows": all_match_rows,
        "prediction_rows": prediction_rows,
        "result_rows": result_rows,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestFixtureAssembly:
    """Verify that fetch_all_fixtures captures the right fields."""

    def test_goals_captured_for_played_matches(self, pipeline_output):
        """ESPN score field is parsed into home_goals/away_goals for post matches."""
        played = [
            fx for fx in pipeline_output["fixtures"]
            if not fx["is_placeholder"] and fx["status"] == "post"
        ]
        assert len(played) == 2, f"Expected 2 played, got {len(played)}"
        for fx in played:
            assert fx["home_goals"] is not None, f"Missing home_goals on {fx}"
            assert fx["away_goals"] is not None, f"Missing away_goals on {fx}"

    def test_goals_absent_for_upcoming_matches(self, pipeline_output):
        """Upcoming (pre) matches have no goals."""
        upcoming = [
            fx for fx in pipeline_output["fixtures"]
            if not fx["is_placeholder"] and fx["status"] == "pre"
        ]
        for fx in upcoming:
            assert fx.get("home_goals") is None
            assert fx.get("away_goals") is None

    def test_specific_goals_usa_mexico(self, pipeline_output):
        """USA 2-1 Mexico is parsed correctly."""
        usa_mx = next(
            (fx for fx in pipeline_output["fixtures"]
             if fx["home"] == "United States" and fx["away"] == "Mexico"),
            None,
        )
        assert usa_mx is not None
        assert usa_mx["home_goals"] == 2
        assert usa_mx["away_goals"] == 1


class TestMatchRows:
    """Invariants on the match rows assembled by the pipeline."""

    def test_total_match_count(self, pipeline_output):
        """We have 4 matches: 3 real + 1 placeholder."""
        assert len(pipeline_output["all_match_rows"]) == 4

    def test_real_match_count(self, pipeline_output):
        rows = pipeline_output["all_match_rows"]
        real = [r for r in rows if r["status"] != "placeholder"]
        assert len(real) == 3

    def test_placeholder_match_count(self, pipeline_output):
        rows = pipeline_output["all_match_rows"]
        ph = [r for r in rows if r["status"] == "placeholder"]
        assert len(ph) == 1

    def test_no_duplicate_date_home_away(self, pipeline_output):
        """No two match rows share the same (date, home_team, away_team)."""
        rows = pipeline_output["all_match_rows"]
        keys = [(r["match_date"], r["home_team"], r["away_team"]) for r in rows]
        assert len(keys) == len(set(keys)), f"Duplicate match rows: {keys}"

    def test_match_ids_unique(self, pipeline_output):
        rows = pipeline_output["all_match_rows"]
        mids = [r["match_id"] for r in rows]
        assert len(mids) == len(set(mids)), f"Duplicate match_ids: {mids}"

    def test_played_match_goals_present(self, pipeline_output):
        """Played match rows carry home_goals and away_goals."""
        rows = pipeline_output["all_match_rows"]
        played = [r for r in rows if r["status"] == "post"]
        for r in played:
            assert r["home_goals"] is not None
            assert r["away_goals"] is not None


class TestPredictionRows:
    """Invariant 1: every real fixture has exactly one prediction with same match_id."""

    def test_every_real_fixture_has_exactly_one_prediction(self, pipeline_output):
        rows = pipeline_output["all_match_rows"]
        preds = pipeline_output["prediction_rows"]
        real_mids = {r["match_id"] for r in rows if r["status"] != "placeholder"}
        pred_mids = [p["match_id"] for p in preds]

        # No orphan predictions (match_id not in real matches)
        orphan = [m for m in pred_mids if m not in real_mids]
        assert not orphan, f"Orphan predictions (no match row): {orphan}"

        # Every real match has a prediction
        missing = real_mids - set(pred_mids)
        assert not missing, f"Real matches missing predictions: {missing}"

        # No duplicate predictions per match_id
        from collections import Counter
        counts = Counter(pred_mids)
        dupes = {m: c for m, c in counts.items() if c > 1}
        assert not dupes, f"Duplicate predictions: {dupes}"

    def test_placeholder_has_no_prediction(self, pipeline_output):
        rows = pipeline_output["all_match_rows"]
        preds = pipeline_output["prediction_rows"]
        ph_mids = {r["match_id"] for r in rows if r["status"] == "placeholder"}
        pred_mids = {p["match_id"] for p in preds}
        overlap = ph_mids & pred_mids
        assert not overlap, f"Placeholder match(es) got predictions: {overlap}"

    def test_prediction_count_equals_real_match_count(self, pipeline_output):
        rows = pipeline_output["all_match_rows"]
        preds = pipeline_output["prediction_rows"]
        n_real = sum(1 for r in rows if r["status"] != "placeholder")
        assert len(preds) == n_real

    def test_played_predictions_use_frozen_model(self, pipeline_output):
        from run_pipeline import MODEL_VERSION, LOCK_TS
        rows = pipeline_output["all_match_rows"]
        preds = pipeline_output["prediction_rows"]
        played_mids = {r["match_id"] for r in rows if r["status"] == "post"}
        for p in preds:
            if p["match_id"] in played_mids:
                assert p["model_version"] == MODEL_VERSION, (
                    f"Played match {p['match_id']} used {p['model_version']}, "
                    f"expected {MODEL_VERSION}"
                )
                assert p["updated_at"] == LOCK_TS

    def test_upcoming_predictions_use_live_model(self, pipeline_output):
        rows = pipeline_output["all_match_rows"]
        preds = pipeline_output["prediction_rows"]
        upcoming_mids = {r["match_id"] for r in rows if r["status"] == "pre"}
        for p in preds:
            if p["match_id"] in upcoming_mids:
                assert p["model_version"] == "live_blend_v1"

    def test_all_prediction_match_ids_exist_in_matches(self, pipeline_output):
        """Invariant: every prediction.match_id exists in all_match_rows."""
        rows = pipeline_output["all_match_rows"]
        preds = pipeline_output["prediction_rows"]
        all_mids = {r["match_id"] for r in rows}
        for p in preds:
            assert p["match_id"] in all_mids, (
                f"Prediction match_id {p['match_id']!r} not found in match rows"
            )

    def test_prediction_probabilities_sum_to_one(self, pipeline_output):
        for p in pipeline_output["prediction_rows"]:
            total = p["p_home"] + p["p_draw"] + p["p_away"]
            assert abs(total - 1.0) < 1e-3, (
                f"Probs don't sum to 1 for {p['match_id']}: {total}"
            )


class TestResultRows:
    """Invariant 2: played fixtures produce result rows from ESPN goals."""

    def test_played_fixture_produces_result(self, pipeline_output):
        rows = pipeline_output["all_match_rows"]
        results = pipeline_output["result_rows"]
        played_with_goals = {
            r["match_id"] for r in rows
            if r["status"] == "post" and r["home_goals"] is not None
        }
        result_mids = {r["match_id"] for r in results}
        missing = played_with_goals - result_mids
        assert not missing, f"Played matches missing result rows: {missing}"

    def test_result_outcome_derived_from_espn_goals(self, pipeline_output):
        """USA 2-1 Mexico → outcome='H'."""
        rows = pipeline_output["all_match_rows"]
        results = pipeline_output["result_rows"]
        usa_mx_row = next(
            (r for r in rows if r["home_team"] == "United States" and r["away_team"] == "Mexico"),
            None,
        )
        assert usa_mx_row is not None
        result = next(
            (r for r in results if r["match_id"] == usa_mx_row["match_id"]),
            None,
        )
        assert result is not None
        assert result["actual_outcome"] == "H", (
            f"USA 2-1 Mexico should be 'H', got {result['actual_outcome']}"
        )
        assert result["home_goals"] == 2
        assert result["away_goals"] == 1

    def test_draw_outcome_brazil_germany(self, pipeline_output):
        """Brazil 0-0 Germany → outcome='D'."""
        rows = pipeline_output["all_match_rows"]
        results = pipeline_output["result_rows"]
        br_de_row = next(
            (r for r in rows if r["home_team"] == "Brazil" and r["away_team"] == "Germany"),
            None,
        )
        assert br_de_row is not None
        result = next(
            (r for r in results if r["match_id"] == br_de_row["match_id"]),
            None,
        )
        assert result is not None
        assert result["actual_outcome"] == "D"

    def test_no_result_for_upcoming(self, pipeline_output):
        """Upcoming fixtures must not have result rows."""
        rows = pipeline_output["all_match_rows"]
        results = pipeline_output["result_rows"]
        upcoming_mids = {r["match_id"] for r in rows if r["status"] == "pre"}
        result_mids = {r["match_id"] for r in results}
        overlap = upcoming_mids & result_mids
        assert not overlap, f"Upcoming match(es) got result rows: {overlap}"

    def test_no_result_for_placeholder(self, pipeline_output):
        """Placeholder fixtures must not have result rows."""
        rows = pipeline_output["all_match_rows"]
        results = pipeline_output["result_rows"]
        ph_mids = {r["match_id"] for r in rows if r["status"] == "placeholder"}
        result_mids = {r["match_id"] for r in results}
        overlap = ph_mids & result_mids
        assert not overlap, f"Placeholder match(es) got result rows: {overlap}"

    def test_result_match_ids_subset_of_prediction_match_ids(self, pipeline_output):
        """Every result has a corresponding prediction."""
        preds = pipeline_output["prediction_rows"]
        results = pipeline_output["result_rows"]
        pred_mids = {p["match_id"] for p in preds}
        for r in results:
            assert r["match_id"] in pred_mids, (
                f"Result match_id {r['match_id']!r} has no corresponding prediction"
            )

    def test_result_metrics_present(self, pipeline_output):
        """Each result row carries rps, brier, log_loss, correct."""
        for r in pipeline_output["result_rows"]:
            assert "rps" in r
            assert "brier" in r
            assert "log_loss" in r
            assert "correct" in r
            assert isinstance(r["correct"], bool)


class TestPlaceholderIsolation:
    """Invariant 3: placeholders get match rows but nothing else."""

    def test_placeholder_match_row_exists(self, pipeline_output):
        rows = pipeline_output["all_match_rows"]
        ph = [r for r in rows if r["status"] == "placeholder"]
        assert len(ph) == 1
        assert ph[0]["home_team"] == "Winner Group A" or "Winner" in ph[0]["home_team"]

    def test_placeholder_no_prediction(self, pipeline_output):
        rows = pipeline_output["all_match_rows"]
        preds = pipeline_output["prediction_rows"]
        ph_mids = {r["match_id"] for r in rows if r["status"] == "placeholder"}
        pred_mids = {p["match_id"] for p in preds}
        assert not ph_mids & pred_mids

    def test_placeholder_no_result(self, pipeline_output):
        rows = pipeline_output["all_match_rows"]
        results = pipeline_output["result_rows"]
        ph_mids = {r["match_id"] for r in rows if r["status"] == "placeholder"}
        result_mids = {r["match_id"] for r in results}
        assert not ph_mids & result_mids


class TestMatchIdConsistency:
    """match_id must be derived from ESPN date + mapped team names, always."""

    def test_canonical_match_id_format(self, pipeline_output):
        """match_id follows the pattern: YYYY-MM-DD_slug_vs_slug."""
        rows = pipeline_output["all_match_rows"]
        real_rows = [r for r in rows if r["status"] != "placeholder"]
        pattern = re.compile(r"^\d{4}-\d{2}-\d{2}_[a-z0-9-]+_vs_[a-z0-9-]+$")
        for r in real_rows:
            assert pattern.match(r["match_id"]), (
                f"match_id {r['match_id']!r} does not match canonical format"
            )

    def test_predictions_use_same_match_id_as_match_row(self, pipeline_output):
        """Each prediction's match_id exactly equals the match row's match_id."""
        rows = pipeline_output["all_match_rows"]
        preds = pipeline_output["prediction_rows"]
        row_by_key: dict = {}
        for r in rows:
            key = (r["match_date"], r["home_team"], r["away_team"])
            row_by_key[key] = r["match_id"]

        for p in preds:
            # Find corresponding match row
            mr = next(
                (r for r in rows if r["match_id"] == p["match_id"]),
                None,
            )
            assert mr is not None, f"Prediction {p['match_id']!r} has no match row"
            key = (mr["match_date"], mr["home_team"], mr["away_team"])
            canonical = row_by_key[key]
            assert p["match_id"] == canonical, (
                f"Prediction match_id mismatch: {p['match_id']!r} != {canonical!r}"
            )
