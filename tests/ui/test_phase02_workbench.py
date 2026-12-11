import pytest
from streamlit.testing.v1 import AppTest

from medical_ai_lab import cohort_ui
from medical_ai_lab.core import ROOT


@pytest.mark.skipif(cohort_ui.summary() is None, reason="No cohort audit exports")
def test_real_phase02_views_keep_freeze_and_fitting_read_only(monkeypatch):
    from medical_ai_lab import phase04_ui, phase05_ui, phase06_ui
    monkeypatch.setattr(phase04_ui, "active", lambda: False)
    monkeypatch.setattr(phase05_ui, "active", lambda: False)
    monkeypatch.setattr(phase06_ui, "active", lambda: False)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert any("90,374" in block.value for block in app.markdown)
    app.radio(key="page").set_value("cohort").run()
    assert not app.exception and all(button.disabled for button in app.button)
    assert any("cohort_v1" in box.value for box in app.info)
    assert any("cohort_sha256" in item.value for item in app.json)
    app.radio(key="page").set_value("data").run()
    assert not app.exception and "Frozen primary cohort" in [tab.label for tab in app.tabs]
    assert "Sensitivity cohort candidate (S1)" in [tab.label for tab in app.tabs]
    app.radio(key="page").set_value("stats").run()
    assert not app.exception
    assert any("Overall cohort" in heading.value for heading in app.subheader)
    app.radio(key="page").set_value("pre").run()
    assert not app.exception and all(button.disabled for button in app.button)
    app.radio(key="page").set_value("train").run()
    assert not app.exception and all(button.disabled for button in app.button)
