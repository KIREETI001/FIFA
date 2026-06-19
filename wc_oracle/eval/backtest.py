from __future__ import annotations
import warnings
import pandas as pd
from wc_oracle.types import Prediction, Outcome, outcome_from_goals
from wc_oracle.ratings.elo import fit_elo
from wc_oracle.models.dixon_coles import DixonColesModel
from wc_oracle.models.blend import HybridPredictor
from wc_oracle.data.worldcup import host_advantage_flag
from wc_oracle.eval.metrics import summarize, rps

def _ensure_outcome(df: pd.DataFrame) -> pd.DataFrame:
    if "outcome" in df.columns:
        return df
    df = df.copy()
    df["outcome"] = [outcome_from_goals(int(h), int(a))
                     for h, a in zip(df["home_score"], df["away_score"])]
    return df

def walk_forward(history: pd.DataFrame, test_set: pd.DataFrame, *, w_dc: float = 0.6,
                 xi: float = 0.0019, minimizer_options: dict | None = None,
                 model: str = "blend", bucket_days: int = 90) -> dict:
    test_set = _ensure_outcome(test_set)
    preds: list[Prediction] = []
    actuals: list[Outcome] = []
    rows: list[dict] = []
    dc_failures: int = 0

    # For the refiner path: precompute the full PIT feature table ONCE over
    # the entire history, then slice it inside each build_refiner_ensemble call.
    # This reduces DC fits from O(test_dates * N_buckets) to O(N_buckets) total.
    prebuilt_pit: "pd.DataFrame | None" = None
    if model == "refiner":
        from wc_oracle.models.ensemble import precompute_pit_features
        try:
            prebuilt_pit = precompute_pit_features(
                history, xi=xi, bucket_days=bucket_days,
                minimizer_options=minimizer_options,
            )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"walk_forward: PIT precomputation failed, falling back to per-date: {exc}",
                RuntimeWarning, stacklevel=2,
            )

    for d in sorted(test_set["date"].unique()):
        train = history[history["date"] < d]
        if train.empty:
            continue
        if model == "refiner":
            from wc_oracle.models.ensemble import build_refiner_ensemble
            _ensemble = build_refiner_ensemble(
                history, d, w_dc=w_dc, xi=xi, minimizer_options=minimizer_options,
                bucket_days=bucket_days, prebuilt_pit_table=prebuilt_pit,
            )
            _predict = _ensemble
        else:
            elo = fit_elo(train)
            try:
                dc = DixonColesModel().fit(history, as_of=d, xi=xi,
                                           minimizer_options=minimizer_options)
            except (ValueError, RuntimeError, KeyError) as exc:
                dc_failures += 1
                warnings.warn(
                    f"DC fit failed for date {d} (falling back to Elo-only): {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                dc = DixonColesModel()
            hp = HybridPredictor(elo, dc, w_dc=w_dc)
            _predict = lambda home, away, host_home, _hp=hp: _hp.predict(home, away, host_home=host_home)

        for row in test_set[test_set["date"] == d].itertuples(index=False):
            host_home = host_advantage_flag(row.home_team, bool(getattr(row, "neutral", False)))
            pred = _predict(row.home_team, row.away_team, host_home)
            actual: Outcome = row.outcome
            preds.append(pred); actuals.append(actual)
            rows.append({
                "date": d, "home": row.home_team, "away": row.away_team,
                "p_home": pred.p_home, "p_draw": pred.p_draw, "p_away": pred.p_away,
                "predicted": pred.argmax(), "actual": actual, "rps": rps(pred, actual),
            })
    return {"summary": summarize(preds, actuals), "rows": rows, "dc_failures": dc_failures}

def baseline_uniform(test_set: pd.DataFrame) -> dict:
    base = Prediction(0.46, 0.27, 0.27)
    test_set = _ensure_outcome(test_set)
    actuals = list(test_set["outcome"])
    return {"summary": summarize([base] * len(actuals), actuals), "rows": []}

def compare_models(history: pd.DataFrame, test_set: pd.DataFrame, **kwargs) -> dict:
    """Run walk_forward with both blend and refiner models, report winner by RPS."""
    blend_res = walk_forward(history, test_set, model="blend", **kwargs)
    refiner_res = walk_forward(history, test_set, model="refiner", **kwargs)
    blend_rps = blend_res["summary"]["rps"]
    refiner_rps = refiner_res["summary"]["rps"]
    winner = "blend" if blend_rps <= refiner_rps else "refiner"
    return {"blend": blend_res, "refiner": refiner_res, "winner": winner}
