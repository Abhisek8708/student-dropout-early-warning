from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_class_list_page_loads():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert int(at.metric[0].value) > 50


def test_single_student_form():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Check one student").run()
    at.slider[0].set_value(40).run()
    at.button[0].click().run()
    assert not at.exception
    assert any("risk" in s.value for s in at.subheader)


def test_model_page():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Model & fairness").run()
    assert not at.exception
