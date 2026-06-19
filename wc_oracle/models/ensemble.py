from __future__ import annotations
import logging
import warnings
import pandas as pd
from datetime import date, timedelta
from wc_oracle.types import Prediction, Outcome, outcome_from_goals
from wc_oracle.ratings.elo import EloEngine, expected_score
from wc_oracle.models.dixon_coles import DixonColesModel
from wc_oracle.models.blend import HybridPredictor, elo_to_prediction
from wc_oracle.models.refiner import XGBRefiner, NotFittedEnoughError
from wc_oracle.models.calibrate import Calibrator
from wc_oracle.features.assemble import assemble_features, features_to_vector, FEATURE_KEYS
from wc_oracle.data.worldcup import host_advantage_flag

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Point-in-time Elo streaming pass
# ---------------------------------------------------------------------------

def _streaming_elo_features(
    df: pd.DataFrame,
) -> dict[int, tuple[float, float]]:
    """One streaming O(N) pass: record PRE-match Elo features for every row.

    Returns {row_integer_index: (elo_diff, elo_expected)} where both values
    reflect only matches that happened *before* this row — genuinely
    point-in-time with zero look-ahead.
    """
    eng = EloEngine()
    result: dict[int, tuple[float, float]] = {}
    for row in df.itertuples():
        idx: int = int(row.Index)  # type: ignore[arg-type]
        home: str = str(row.home_team)
        away: str = str(row.away_team)
        host_home = host_advantage_flag(home, bool(getattr(row, "neutral", False)))

        # Record PRE-update ratings
        adv = eng.home_adv if host_home else 0.0
        elo_diff = eng.rating(home) - eng.rating(away)
        elo_exp = expected_score(eng.rating(home), eng.rating(away), home_adv=adv)
        result[idx] = (elo_diff, elo_exp)

        # NOW apply the update so subsequent rows see this match in history
        eng.update(
            home, away,
            int(row.home_score), int(row.away_score),
            str(row.tournament), host_home,
        )
    return result


# ---------------------------------------------------------------------------
# Periodic DC bucket fits
# ---------------------------------------------------------------------------

def _bucket_dc_fits(
    df: pd.DataFrame,
    bucket_days: int = 90,
    xi: float = 0.0019,
    minimizer_options: dict | None = None,
) -> list[tuple[date, DixonColesModel]]:
    """Fit DC once per ~90-day bucket, strictly on data before bucket start.

    Returns a list of (bucket_start_date, fitted_DC) sorted ascending.
    The caller selects the latest bucket_start <= match_date for each match.
    """
    if df.empty:
        return []
    min_d: date = df["date"].min()
    max_d: date = df["date"].max()
    fits: list[tuple[date, DixonColesModel]] = []

    d = min_d
    while d <= max_d + timedelta(days=bucket_days):
        train_before = df[df["date"] < d]
        if not train_before.empty:
            try:
                dc = DixonColesModel().fit(
                    df, as_of=d, xi=xi, minimizer_options=minimizer_options
                )
                fits.append((d, dc))
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"DC bucket fit failed for bucket_start={d}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        d = d + timedelta(days=bucket_days)

    return fits


def _select_dc(
    bucket_fits: list[tuple[date, DixonColesModel]],
    match_date: date,
) -> DixonColesModel | None:
    """Return the DC fit whose bucket start is <= match_date (latest one)."""
    chosen: DixonColesModel | None = None
    for bucket_start, dc in bucket_fits:
        if bucket_start <= match_date:
            chosen = dc
        else:
            break
    return chosen


# ---------------------------------------------------------------------------
# Full point-in-time feature table
# ---------------------------------------------------------------------------

def precompute_pit_features(
    df: pd.DataFrame,
    xi: float = 0.0019,
    bucket_days: int = 90,
    minimizer_options: dict | None = None,
) -> pd.DataFrame:
    """Precompute point-in-time feature table over the supplied history.

    Each row corresponds to one match.  Elo features are streaming (O(N),
    genuinely point-in-time).  DC features come from the latest periodic
    bucket fit whose bucket_start <= match_date (leak-free).  Form features
    use match_date as as_of.

    Returns a DataFrame with columns = FEATURE_KEYS + ['date','outcome'],
    same row order as df (after sort by date).
    """
    from wc_oracle.features.form import form_features

    df = df.sort_values("date").reset_index(drop=True)

    # 1. Streaming Elo pass (O(N), genuinely leak-free)
    elo_feats = _streaming_elo_features(df)  # {integer_index -> (elo_diff, elo_exp)}

    # 2. Periodic DC bucket fits
    bucket_fits = _bucket_dc_fits(
        df, bucket_days=bucket_days, xi=xi, minimizer_options=minimizer_options
    )

    records: list[dict] = []
    for row in df.itertuples():
        idx: int = int(row.Index)  # type: ignore[arg-type]
        match_date: date = row.date  # type: ignore[assignment]
        home: str = str(row.home_team)
        away: str = str(row.away_team)
        host_home = host_advantage_flag(home, bool(getattr(row, "neutral", False)))

        elo_diff, elo_exp = elo_feats[idx]

        # DC features from the appropriate bucket
        dc = _select_dc(bucket_fits, match_date)
        if dc is not None:
            try:
                dc_pred = dc.predict(home, away)
                dc_p_home = float(dc_pred.p_home)
                dc_p_draw = float(dc_pred.p_draw)
                dc_p_away = float(dc_pred.p_away)
            except (KeyError, RuntimeError):
                fb = elo_to_prediction(elo_exp)
                dc_p_home, dc_p_draw, dc_p_away = fb.p_home, fb.p_draw, fb.p_away
        else:
            fb = elo_to_prediction(elo_exp)
            dc_p_home, dc_p_draw, dc_p_away = fb.p_home, fb.p_draw, fb.p_away

        # Form features (strictly before match_date — already enforced by form_features)
        ff = form_features(df, home, away, match_date)

        outcome: Outcome = outcome_from_goals(int(row.home_score), int(row.away_score))  # type: ignore[arg-type]

        records.append({
            "date": match_date,
            "outcome": outcome,
            "elo_diff": float(elo_diff),
            "elo_expected": float(elo_exp),
            "dc_p_home": dc_p_home,
            "dc_p_draw": dc_p_draw,
            "dc_p_away": dc_p_away,
            "ppg_diff": float(ff["ppg_diff"]),
            "gf_diff": float(ff["gf_diff"]),
            "ga_diff": float(ff["ga_diff"]),
            "form_diff": float(ff["form_diff"]),
            "rest_diff": float(ff["rest_diff"]),
            "host_home": float(host_home),
            "value_ratio": 0.5,  # squad values not used in walk-forward path
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Main ensemble builder
# ---------------------------------------------------------------------------

def build_refiner_ensemble(
    history: pd.DataFrame,
    as_of: date,
    *,
    w_dc: float = 0.6,
    xi: float = 0.0019,
    minimizer_options: dict | None = None,
    bucket_days: int = 90,
    prebuilt_pit_table: pd.DataFrame | None = None,
):
    """Build a predictor callable from history, using only date < as_of data.

    Point-in-time Elo features via a streaming pass (O(N), genuinely leak-free).
    Point-in-time DC features via periodic bucket refits (~90-day windows).
    XGBoost trained on the precomputed feature table; calibrator fitted on a
    held-out chronological 20% slice disjoint from XGB training.

    Args:
        prebuilt_pit_table: Optional pre-computed PIT feature table covering the
            full history (from precompute_pit_features(history, ...)).  When
            supplied, the expensive bucket-DC-fit step is skipped and the table
            is simply sliced to date < as_of.  This makes the walk-forward loop
            O(1) in DC fits per step instead of O(N_buckets).

    Returns a callable (home, away, host_home) -> Prediction.
    Falls back to plain blend if not enough training data for XGBRefiner.
    """
    from wc_oracle.ratings.elo import fit_elo

    train = history[history["date"] < as_of].copy().sort_values("date").reset_index(drop=True)

    # Fresh Elo + DC for inference at test time (as_of = as_of, no leakage)
    elo = fit_elo(train)

    try:
        dc = DixonColesModel().fit(
            history, as_of=as_of, xi=xi, minimizer_options=minimizer_options
        )
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"DC fit failed for as_of={as_of}: {exc}", RuntimeWarning, stacklevel=2)
        dc = DixonColesModel()

    hybrid = HybridPredictor(elo, dc, w_dc=w_dc)

    # ------------------------------------------------------------------
    # Obtain point-in-time training features (leak-free)
    # ------------------------------------------------------------------
    n_train = len(train)
    n_xgb = max(0, int(0.8 * n_train))

    pit_table: pd.DataFrame | None = None
    if n_xgb >= 50:
        if prebuilt_pit_table is not None:
            # Fast path: slice the pre-built table (zero extra DC fits)
            pit_table = prebuilt_pit_table[prebuilt_pit_table["date"] < as_of].reset_index(drop=True)
        else:
            # Slow path: compute from scratch (used when called standalone)
            try:
                pit_table = precompute_pit_features(
                    train,
                    xi=xi,
                    bucket_days=bucket_days,
                    minimizer_options=minimizer_options,
                )
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"PIT feature precomputation failed: {exc}", RuntimeWarning, stacklevel=2
                )

    # ------------------------------------------------------------------
    # Fit XGBRefiner on first 80% of pit_table rows
    # ------------------------------------------------------------------
    refiner: XGBRefiner | None = None
    fallback_count = 0

    if pit_table is not None and n_xgb >= 50:
        xgb_pit = pit_table.iloc[:n_xgb]
        X_xgb: list[list[float]] = []
        y_xgb: list[Outcome] = []
        for _, r in xgb_pit.iterrows():
            try:
                vec = [float(r[k]) for k in FEATURE_KEYS]
                X_xgb.append(vec)
                y_xgb.append(r["outcome"])
            except (KeyError, ValueError):
                fallback_count += 1
                continue

        try:
            refiner = XGBRefiner().fit(X_xgb, y_xgb)
        except NotFittedEnoughError as exc:
            log.debug("XGBRefiner not fitted: %s", exc)

    if fallback_count:
        log.warning(
            "build_refiner_ensemble: %d rows dropped during XGB feature assembly",
            fallback_count,
        )

    # ------------------------------------------------------------------
    # Fit Calibrator on held-out last 20% (chronologically later, disjoint)
    # ------------------------------------------------------------------
    calibrator = Calibrator()
    cal_sample_count = 0

    if refiner is not None and pit_table is not None and n_xgb < len(pit_table):
        cal_pit = pit_table.iloc[n_xgb:]
        cal_probs: list[Prediction] = []
        cal_actuals: list[Outcome] = []
        for _, r in cal_pit.iterrows():
            try:
                vec = [float(r[k]) for k in FEATURE_KEYS]
                xgb_pred = refiner.predict_one(vec)
                cal_probs.append(xgb_pred)
                cal_actuals.append(r["outcome"])
            except (KeyError, ValueError, RuntimeError):
                continue
        cal_sample_count = len(cal_probs)
        if cal_sample_count >= 30:
            calibrator.fit(cal_probs, cal_actuals)
            log.info(
                "Calibrator fitted on %d held-out samples (T=%.3f)",
                cal_sample_count,
                calibrator._T,
            )
        else:
            log.debug(
                "Calibrator skipped: only %d held-out samples (<30)", cal_sample_count
            )

    log.info(
        "build_refiner_ensemble: as_of=%s  n_train=%d  n_xgb=%d  refiner=%s  "
        "cal_samples=%d  cal_fitted=%s",
        as_of, n_train, n_xgb,
        "fitted" if refiner is not None else "None",
        cal_sample_count, calibrator.fitted,
    )

    # ------------------------------------------------------------------
    # Inference closure
    # ------------------------------------------------------------------
    inference_fallbacks = 0

    def predict(home: str, away: str, host_home: bool) -> Prediction:
        nonlocal inference_fallbacks
        blend_pred = hybrid.predict(home, away, host_home)
        if refiner is None:
            return blend_pred
        try:
            feats = assemble_features(elo, dc, train, home, away, as_of, host_home)
            xgb_raw = refiner.predict_one(features_to_vector(feats))
            xgb_pred = calibrator.apply(xgb_raw)
            # 50/50 blend of calibrated refiner and DC hybrid
            h = 0.5 * xgb_pred.p_home + 0.5 * blend_pred.p_home
            dv = 0.5 * xgb_pred.p_draw + 0.5 * blend_pred.p_draw
            a = 0.5 * xgb_pred.p_away + 0.5 * blend_pred.p_away
            s = h + dv + a
            return Prediction(h / s, dv / s, a / s)
        except (KeyError, RuntimeError, ValueError) as exc:
            inference_fallbacks += 1
            log.debug("Refiner inference fallback for %s vs %s: %s", home, away, exc)
            return blend_pred

    return predict
