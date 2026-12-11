from streamlit.testing.v1 import AppTest

from medical_ai_lab.core import ROOT


def test_sealed_overview_and_development_controls():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not at.exception
    assert any("Frozen patient partitions" in item.value for item in at.subheader)
    at.radio(key="page").set_value("data").run()
    assert not at.exception
    assert sum("Historical row previews" in item.value for item in at.info) == 3
    at.radio(key="page").set_value("pre").run()
    assert not at.exception and any("Locked feature policy" in item.value for item in at.subheader)
    at.radio(key="page").set_value("experiments").run()
    assert not at.exception
    assert at.button(key="p3_formal_lock").disabled
