from __future__ import annotations
import sys
from datetime import timedelta
import pandas as pd
from wc_oracle.data.sources import fetch_international_results
from wc_oracle.data.loader import load_matches
from wc_oracle.data.worldcup import wc2026_matches, host_advantage_flag
from wc_oracle.ratings.elo import fit_elo
from wc_oracle.models.dixon_coles import DixonColesModel
from wc_oracle.models.blend import HybridPredictor
from wc_oracle.eval.backtest import walk_forward, baseline_uniform, compare_models
from wc_oracle.types import Prediction

# _FIT_OPTS is kept for the backtest walk-forward where many DC fits are
# done sequentially and wall-clock time matters.  For a single live
# prediction we let the model converge fully (no cap needed because
# penaltyblog is the primary path and converges in ~12 s).
_FIT_OPTS = {"maxiter": 60, "maxfun": 6000}

def _load_all(cache_dir: str) -> pd.DataFrame:
    return load_matches(fetch_international_results(cache_dir))

def cmd_predict_from_df(df: pd.DataFrame, home: str, away: str) -> Prediction:
    elo = fit_elo(df)
    # Use as_of = max(date) + 1 day so ALL matches in df (including the
    # most recent date) are included in the training window.  Previously
    # as_of = max(date) excluded matches ON the latest date because the
    # filter is date < as_of.  Elo already uses all rows; this makes DC
    # consistent with it.
    as_of = max(df["date"]) + timedelta(days=1)
    try:
        dc = DixonColesModel().fit(df, as_of=as_of)
    except Exception:
        dc = DixonColesModel()
    return HybridPredictor(elo, dc).predict(home, away, host_home=host_advantage_flag(home, False))

def cmd_backtest_from_df(df: pd.DataFrame, test_set: pd.DataFrame) -> dict:
    return walk_forward(df, test_set)

def cmd_backtest(cache_dir: str = "data/raw") -> dict:
    df = _load_all(cache_dir)
    test = wc2026_matches(df)
    # bucket_days=365: one DC refit per year inside precompute_pit_features,
    # keeping the refiner walk-forward fast while remaining leak-free.
    cmp = compare_models(df, test, minimizer_options=_FIT_OPTS, bucket_days=365)
    blend_s = cmp["blend"]["summary"]
    ref_s = cmp["refiner"]["summary"]
    base_s = baseline_uniform(test)["summary"]
    dc_failures = cmp["blend"].get("dc_failures", 0)
    n = blend_s["n"]
    print(f"WC2026 backtest on {n} played matches")
    print(f"  Blend    RPS={blend_s['rps']:.4f}  Brier={blend_s['brier']:.4f}  Acc={blend_s['accuracy']:.3f}")
    print(f"  Refiner  RPS={ref_s['rps']:.4f}  Brier={ref_s['brier']:.4f}  Acc={ref_s['accuracy']:.3f}")
    print(f"  Baseline RPS={base_s['rps']:.4f}  Brier={base_s['brier']:.4f}  Acc={base_s['accuracy']:.3f}")
    print(f"  DC fit failures (fell back to Elo-only): {dc_failures}")
    print(f"  Winner: {cmp['winner']} (lower RPS wins)")
    return cmp

def cmd_predict(home: str, away: str, cache_dir: str = "data/raw") -> Prediction:
    pred = cmd_predict_from_df(_load_all(cache_dir), home, away)
    print(f"{home} vs {away}: H={pred.p_home:.1%}  D={pred.p_draw:.1%}  A={pred.p_away:.1%}")
    return pred

def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        print("usage: python -m wc_oracle.cli [backtest | predict HOME AWAY]"); return 1
    if argv[0] == "backtest":
        cmd_backtest(); return 0
    if argv[0] == "predict" and len(argv) >= 3:
        cmd_predict(argv[1], argv[2]); return 0
    print("unknown command"); return 1

if __name__ == "__main__":
    raise SystemExit(main())
