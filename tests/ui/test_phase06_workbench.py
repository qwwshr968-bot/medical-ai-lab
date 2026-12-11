from streamlit.testing.v1 import AppTest

from medical_ai_lab.core import ROOT


def test_calibration_decision_curve_and_locked_proposal_views():
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=45).run()
    assert not app.exception
    assert any(metric.label=="Train OOF calibrators" and metric.value=="6" for metric in app.metric)
    app.radio(key="page").set_value("eval").run()
    assert not app.exception
    assert {"Probability calibration","Decision curve analysis","0.50 technical reference"} <= {
        tab.label for tab in app.tabs}
    app.selectbox(key="p6_dca_method").set_value("isotonic").run()
    assert not app.exception
    app.radio(key="page").set_value("train").run()
    assert not app.exception
    assert any(b.label=="Further optimization locked" and b.disabled for b in app.button)
    app.radio(key="page").set_value("risk").run()
    assert not app.exception and all(b.disabled for b in app.button)
