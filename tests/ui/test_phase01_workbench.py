import pytest
from streamlit.testing.v1 import AppTest

from medical_ai_lab import uci_ui
from medical_ai_lab.core import ROOT
from medical_ai_lab.uci_audit import PREVIEW_FIELDS


@pytest.mark.skipif(uci_ui.summary() is None, reason="Phase 1 aggregate audit not generated")
@pytest.mark.parametrize(("locale", "title"), [("en", "Data Explorer"), ("zh", "数据浏览"), ("ja", "データ探索")])
def test_official_explorer_in_three_languages(locale, title, monkeypatch, tmp_path):
    monkeypatch.setattr(uci_ui, "SPLIT", tmp_path)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.selectbox(key="locale").set_value(locale).run()
    app.radio(key="page").set_value("data").run()
    assert app.title[0].value == title and not app.exception
    app.text_input(key="uci_field_search").input("A1Cresult").run()
    assert list(app.dataframe[0].value.field) == ["A1Cresult"]
    official_preview = next(table.value for table in app.dataframe
                            if tuple(table.value.columns) == PREVIEW_FIELDS)
    assert len(official_preview) == 25
    app.radio(key="page").set_value("cohort").run()
    assert not app.exception and all(widget.disabled for widget in app.button)
