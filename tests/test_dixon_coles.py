def test_inspect_penaltyblog_api():
    from penaltyblog import models
    names = [n for n in dir(models) if "Model" in n or "Goal" in n or "Dixon" in n or "Coles" in n]
    print("penaltyblog model classes:", names)
    assert names

def test_time_weights_decay():
    from datetime import date
    import numpy as np
    from wc_oracle.models.dixon_coles import time_weights
    w = time_weights([date(2025,1,1), date(2026,1,1)], as_of=date(2026,6,1), xi=0.0019)
    assert w[1] > w[0] > 0
    assert np.all(w >= 0)

def test_dixon_coles_predicts_normalized(synth_history):
    from datetime import date
    from wc_oracle.models.dixon_coles import DixonColesModel
    m = DixonColesModel().fit(synth_history, as_of=date(2025, 3, 1))
    pred = m.predict("A", "B")
    assert abs(sum(pred.as_tuple()) - 1.0) < 1e-6
    assert pred.p_home > pred.p_away
