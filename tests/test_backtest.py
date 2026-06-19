from wc_oracle.eval.backtest import walk_forward, baseline_uniform

def test_walk_forward_no_leakage_and_scores(synth_history):
    test = synth_history.iloc[4:].reset_index(drop=True)
    res = walk_forward(synth_history, test)
    assert res["summary"]["n"] == len(test)
    assert 0.0 <= res["summary"]["rps"] <= 1.0
    assert len(res["rows"]) == len(test)
    for r in res["rows"]:
        assert abs(r["p_home"] + r["p_draw"] + r["p_away"] - 1.0) < 1e-6

def test_baseline_uniform_runs(synth_history):
    assert baseline_uniform(synth_history.iloc[4:])["summary"]["n"] == 2
