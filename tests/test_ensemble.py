from datetime import date
import pandas as pd
from wc_oracle.models.ensemble import build_refiner_ensemble, precompute_pit_features, _streaming_elo_features
from wc_oracle.eval.backtest import walk_forward, compare_models
from wc_oracle.types import Prediction
from wc_oracle.ratings.elo import fit_elo


def test_build_refiner_ensemble_returns_callable(synth_history):
    """build_refiner_ensemble returns a callable that produces valid Predictions."""
    predictor = build_refiner_ensemble(synth_history, as_of=date(2025, 2, 15))
    pred = predictor("A", "B", False)
    assert isinstance(pred, Prediction)
    assert abs(pred.p_home + pred.p_draw + pred.p_away - 1.0) < 1e-6
    assert pred.p_home >= 0 and pred.p_draw >= 0 and pred.p_away >= 0


def test_walk_forward_refiner_runs(synth_history):
    """walk_forward with model='refiner' should run without error."""
    test = synth_history.iloc[4:].copy()  # last 2 rows as test
    history = synth_history.iloc[:4].copy()
    result = walk_forward(history, test, model="refiner")
    assert "summary" in result
    assert "rows" in result
    assert result["summary"]["n"] >= 0


def test_walk_forward_blend_default_unchanged(synth_history):
    """Default model='blend' must still work (existing test contract)."""
    test = synth_history.iloc[4:].copy()
    history = synth_history.iloc[:4].copy()
    result = walk_forward(history, test)
    assert result["summary"]["n"] >= 0


def test_compare_models_returns_winner(synth_history):
    """compare_models returns dict with blend, refiner keys and a winner."""
    test = synth_history.iloc[4:].copy()
    history = synth_history.iloc[:4].copy()
    result = compare_models(history, test)
    assert "blend" in result
    assert "refiner" in result
    assert result["winner"] in ("blend", "refiner")


# ---------------------------------------------------------------------------
# Leakage regression tests (FIX 1)
# ---------------------------------------------------------------------------

def _make_history_3teams() -> pd.DataFrame:
    """Synthetic 10-match history across 3 teams for leakage tests."""
    rows = [
        ("2024-01-01", "A", "B", 2, 0, "Friendly", False),
        ("2024-01-08", "B", "C", 1, 1, "Friendly", False),
        ("2024-01-15", "C", "A", 0, 3, "Friendly", False),
        ("2024-02-01", "A", "C", 1, 0, "FIFA World Cup", False),
        ("2024-02-08", "B", "A", 0, 2, "FIFA World Cup", False),
        ("2024-02-15", "C", "B", 2, 2, "FIFA World Cup", False),
        ("2024-03-01", "A", "B", 1, 1, "Friendly", False),
        ("2024-03-08", "B", "C", 3, 0, "Friendly", False),
        ("2024-03-15", "C", "A", 1, 2, "Friendly", False),
        ("2024-04-01", "A", "C", 0, 1, "Friendly", False),
    ]
    df = pd.DataFrame(rows, columns=[
        "date", "home_team", "away_team", "home_score", "away_score",
        "tournament", "neutral",
    ])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def test_streaming_elo_features_are_point_in_time():
    """Each match's elo_diff must equal Elo computed from only prior matches.

    Specifically: for match at position i, elo_diff from the streaming pass
    must match elo_diff from fit_elo on df.iloc[:i] (strictly prior data).
    """
    df = _make_history_3teams().sort_values("date").reset_index(drop=True)
    elo_feats = _streaming_elo_features(df)

    for i, row in enumerate(df.itertuples(index=False)):
        home = str(row.home_team)
        away = str(row.away_team)

        # Ground-truth: fit Elo on strictly prior matches only
        prior = df.iloc[:i]
        if prior.empty:
            expected_diff = 0.0  # both teams start at 1500
        else:
            eng = fit_elo(prior)
            expected_diff = eng.rating(home) - eng.rating(away)

        streaming_diff, _ = elo_feats[i]
        assert abs(streaming_diff - expected_diff) < 1e-6, (
            f"Leakage detected at row {i} ({row.date} {home} vs {away}): "
            f"streaming elo_diff={streaming_diff:.4f} but correct PIT value={expected_diff:.4f}"
        )


def test_poisoning_future_row_does_not_change_earlier_features():
    """Inserting a future match must not alter earlier matches' streaming Elo features.

    This proves the streaming pass has no look-ahead: poison the dataset by
    injecting a future match, recompute features, and assert that the original
    rows' elo_diff values are identical to those computed without the poison row.
    """
    df = _make_history_3teams().sort_values("date").reset_index(drop=True)

    # Compute features on clean data
    clean_feats = _streaming_elo_features(df)

    # Poison: add a future match between A and B
    future_row = pd.DataFrame([{
        "date": date(2025, 1, 1),
        "home_team": "A", "away_team": "B",
        "home_score": 5, "away_score": 0,
        "tournament": "Friendly", "neutral": False,
    }])
    df_poisoned = pd.concat([df, future_row], ignore_index=True)
    df_poisoned = df_poisoned.sort_values("date").reset_index(drop=True)

    poisoned_feats = _streaming_elo_features(df_poisoned)

    # The original rows (all with dates before 2025-01-01) must be unaffected.
    # Map by (date, home_team, away_team) to align across re-indexed DataFrames.
    clean_lookup = {}
    for i, row in enumerate(df.itertuples(index=False)):
        row_date: date = row.date  # type: ignore[assignment]
        key = (row_date, str(row.home_team), str(row.away_team))
        clean_lookup[key] = clean_feats[i]

    for i, row in enumerate(df_poisoned.itertuples(index=False)):
        row_date: date = row.date  # type: ignore[assignment]
        if row_date >= date(2025, 1, 1):
            continue  # skip the poison row itself
        key = (row_date, str(row.home_team), str(row.away_team))
        poisoned_diff, _ = poisoned_feats[i]
        clean_diff, _ = clean_lookup[key]
        assert abs(poisoned_diff - clean_diff) < 1e-6, (
            f"Poison row changed earlier feature at {key}: "
            f"clean={clean_diff:.4f} vs poisoned={poisoned_diff:.4f}"
        )


def test_precompute_pit_features_elo_matches_streaming():
    """precompute_pit_features elo_diff column must match _streaming_elo_features."""
    df = _make_history_3teams().sort_values("date").reset_index(drop=True)

    # Use unfitted (empty) DC — only care about Elo columns here
    pit = precompute_pit_features(df, bucket_days=90)

    streaming = _streaming_elo_features(df)

    for i, (_, pit_row) in enumerate(pit.iterrows()):
        expected_diff, _ = streaming[i]
        assert abs(float(pit_row["elo_diff"]) - expected_diff) < 1e-6, (
            f"pit_features elo_diff mismatch at row {i}: "
            f"pit={pit_row['elo_diff']:.4f} streaming={expected_diff:.4f}"
        )
