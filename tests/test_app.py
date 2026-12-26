from pathlib import Path

from streamlit.testing.v1 import AppTest

from agent import common

APP = str(Path(__file__).resolve().parent.parent / "agent" / "app.py")


def test_app_loads_and_records_a_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "LOG", tmp_path / "log.jsonl")
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    at.text_input[0].input("Sam")
    next(b for b in at.button if b.label == "Approve").click().run()
    assert not at.exception and (tmp_path / "log.jsonl").exists()
