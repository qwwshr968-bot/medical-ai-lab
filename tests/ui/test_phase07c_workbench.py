"""Exercise the rendered clinical research controls against real published evidence."""
from streamlit.testing.v1 import AppTest

from medical_ai_lab.core import ROOT


def test_clinical_pages_use_real_phase07c_evidence():
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
    app.radio(key="page").set_value("stats").run()
    assert not app.exception and any(panel.label=="Outcome-stratified Table 2" for panel in app.tabs)
    app.radio(key="page").set_value("xai").run()
    app.selectbox(key="p7c_reference_model").set_value("xgb").run()
    assert not app.exception and any("probability reconstruction verified" in m.value for m in app.caption)
    assert any(p.label=="Individual waterfall" for p in app.tabs)
    app.radio(key="page").set_value("p7c_association").run()
    app.selectbox(key="p7c_variable").set_value("A1Cresult").run()
    assert not app.exception and any(x.label=="Group ablation" for x in app.tabs)
    app.radio(key="page").set_value("experiments").run()
    assert not app.exception and app.button(key="p7c_resume").disabled
    app.radio(key="page").set_value("risk").run()
    assert not app.exception and all(widget.disabled for widget in app.button)
