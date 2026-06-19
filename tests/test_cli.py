from wc_oracle.cli import cmd_predict_from_df, cmd_backtest_from_df

def test_cmd_predict_from_df(synth_history):
    pred = cmd_predict_from_df(synth_history, "A", "B")
    assert abs(sum(pred.as_tuple()) - 1.0) < 1e-6

def test_cmd_backtest_from_df(synth_history):
    res = cmd_backtest_from_df(synth_history, synth_history.iloc[4:])
    assert res["summary"]["n"] == 2
