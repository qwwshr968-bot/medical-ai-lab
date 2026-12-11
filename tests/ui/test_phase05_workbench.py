from streamlit.testing.v1 import AppTest

from medical_ai_lab.core import ROOT
from medical_ai_lab.phase04_run import VALIDATION_LABEL


def test_ensemble_workbench_uses_the_locked_plan(monkeypatch):
    from medical_ai_lab import phase06_ui
    monkeypatch.setattr(phase06_ui, "active", lambda: False)
    app = AppTest.from_file(str(ROOT/"app.py"),default_timeout=45).run()
    assert not app.exception
    assert any(metric.label=="Completed classifier fits" and metric.value.endswith("/242") for metric in app.metric)
    app.radio(key="page").set_value("train").run()
    assert not app.exception and app.button(key="p5_start").disabled
    assert any(tab.label=="Random Forest" for tab in app.tabs)
    assert any(button.label=="Formal calibration locked" and button.disabled for button in app.button)
    app.radio(key="page").set_value("eval").run()
    assert not app.exception and any(caption.value==VALIDATION_LABEL for caption in app.caption)
    app.radio(key="page").set_value("risk").run()
    assert not app.exception and all(button.disabled for button in app.button)
