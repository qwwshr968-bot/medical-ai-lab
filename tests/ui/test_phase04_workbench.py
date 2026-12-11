from streamlit.testing.v1 import AppTest

from medical_ai_lab.core import ROOT
from medical_ai_lab.phase04_run import VALIDATION_LABEL


def test_clinical_baseline_dashboard_uses_published_checkpoints(monkeypatch):
    from medical_ai_lab import phase05_ui, phase06_ui
    monkeypatch.setattr(phase05_ui, "active", lambda: False)
    monkeypatch.setattr(phase06_ui, "active", lambda: False)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception
    assert any(item.value == "42/42" for item in app.metric)
    app.radio(key="page").set_value("train").run()
    assert not app.exception
    assert app.button(key="p4_start").disabled
    assert any("Random Forest and XGBoost" in button.label and button.disabled for button in app.button)
    app.radio(key="page").set_value("eval").run()
    assert not app.exception
    assert any(item.value == VALIDATION_LABEL for item in app.caption)
    assert any(item.label == "C search" for item in app.tabs)
    app.radio(key="page").set_value("experiments").run()
    assert not app.exception
    assert all(app.button(key=key).disabled for key in ("p4_pause", "p4_cancel", "p4_resume"))
    app.radio(key="page").set_value("risk").run()
    assert not app.exception
    assert all(button.disabled for button in app.button)
