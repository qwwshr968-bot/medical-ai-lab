"""Exercise test-only workbench routes with no ability to train."""
from streamlit.testing.v1 import AppTest
from medical_ai_lab.core import ROOT


def test_internal_holdout_and_fairness_views_only_read_frozen_results():
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=90).run()
    app.radio(key="page").set_value("p8_evaluation").run()
    assert not app.exception
    assert any(m.label=="Independent patients" and m.value=="9,696" for m in app.metric)
    assert any(t.label=="Calibration" for t in app.tabs)
    app.selectbox(key="p8_threshold").set_value(.15).run()
    assert not app.exception
    app.radio(key="page").set_value("fair").run()
    app.radio(key="p8_factor").set_value("race").run()
    app.selectbox(key="p8_fair_model").set_value("XGBoost").run()
    assert not app.exception and "Calibration" in {x.label for x in app.tabs}
    app.radio(key="page").set_value("risk").run()
    assert not app.exception and all(button.disabled for button in app.button)
