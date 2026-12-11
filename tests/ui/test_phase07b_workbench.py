from streamlit.testing.v1 import AppTest

from medical_ai_lab.core import ROOT


def test_nested_workbench_scope_and_controls():
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=45).run()
    assert not app.exception
    assert any(item.value=="340/340" for item in app.metric)
    app.radio(key="page").set_value("p7b_experiment").run()
    assert not app.exception and app.button(key="p7b_start").disabled and app.button(key="p7b_resume").disabled
    assert any(c.value.startswith("Failed attempts ") and "Reattempted tasks " in c.value for c in app.caption)
    assert any({"Arm","Outer","Selection","Weight","Feature set"}==set(table.value.columns)
               for table in app.dataframe)
    app.radio(key="page").set_value("p7b_compare").run()
    assert not app.exception
    assert {"Historical Validation Results","Nested Development CV Results"}.issubset(t.label for t in app.tabs)
    assert any(c.value=="Not Independent Test Results" for c in app.caption)
    app.radio(key="page").set_value("risk").run()
    assert not app.exception and all(b.disabled for b in app.button)
