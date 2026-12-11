from streamlit.testing.v1 import AppTest

from medical_ai_lab import ui
from medical_ai_lab.core import LABEL, ROOT
from medical_ai_lab.i18n import LOCALES, STRINGS, translate


def app(monkeypatch):
    monkeypatch.setattr(ui, "list_runs", lambda: [])
    monkeypatch.setattr(ui.phase04_ui, "active", lambda: False)
    monkeypatch.setattr(ui.phase05_ui, "active", lambda: False)
    monkeypatch.setattr(ui.phase06_ui, "active", lambda: False)
    monkeypatch.setattr(ui.phase07b_ui, "active", lambda: False)
    monkeypatch.setattr(ui.phase07c_ui, "active", lambda: False)
    monkeypatch.setattr(ui.phase08_ui, "active", lambda: False)
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()


def test_thirteen_pages_and_formal_action_locks(monkeypatch):
    at = app(monkeypatch)
    assert len(at.radio(key="page").options) == 13
    pages = ("overview", "data", "cohort", "stats", "pre", "train", "eval",
             "xai", "fair", "risk", "experiments", "reports", "settings")
    for page in pages:
        at.radio(key="page").set_value(page).run()
        assert not at.exception, page
        assert at.title[0].value == ("Medical AI Lab" if page == "overview" else translate(page, "en"))
        if page in {"data", "pre", "train", "eval", "xai", "fair", "experiments", "reports"}:
            assert any(item.value == LABEL for item in at.warning), page
        if page == "eval":
            assert "Awaiting Experiment" in at.info[0].value
        if page in {"cohort", "pre", "train", "risk"}:
            assert all(widget.disabled for widget in at.button), page


def test_locale_switch_and_fallback(monkeypatch, caplog):
    assert all(len(texts) == len(LOCALES) and all(texts) for texts in STRINGS.values())
    at = app(monkeypatch)
    for locale, title in [("zh", "数据浏览"), ("ja", "データ探索"), ("en", "Data Explorer")]:
        at.selectbox(key="locale").set_value(locale).run()
        at.radio(key="page").set_value("data").run()
        assert not at.exception and at.title[0].value == title
    monkeypatch.setitem(STRINGS, "fallback", ("English only", "", ""))
    assert translate("fallback", "zh") == "English only"
    assert "Missing translation zh / fallback" in caplog.text


def test_confirmation_is_invalidated_by_configuration_change(monkeypatch):
    at = app(monkeypatch)
    at.radio(key="page").set_value("train").run()
    assert at.button[0].disabled
    at.checkbox[0].check().run()
    assert not at.button[0].disabled
    at.multiselect(key="models").set_value(["dummy"]).run()
    assert at.button[0].disabled
    assert '"models":["dummy"]' in at.code[0].value
