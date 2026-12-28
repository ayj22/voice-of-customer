from pathlib import Path

from streamlit.testing.v1 import AppTest

from agent import board, decide

APP = str(Path(__file__).resolve().parent.parent / "agent" / "app.py")


def choose(at, option):
    """Fill in the decision form with the choice at this position and send it."""
    box = next(s for s in at.selectbox if s.label == "Your choice")
    box.select_index(option)
    next(b for b in at.button if b.label == "Record my decision").click()
    return at.run()


def test_a_decision_is_recorded_with_its_forecast_and_checked_later(tmp_path, monkeypatch):
    monkeypatch.setattr(board, "LOG", tmp_path / "choices.jsonl")
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    choose(at, 1)
    assert any("Enter who" in e.value for e in at.error) and not board.LOG.exists()
    next(t for t in at.text_input if t.label == "Your name").input("Sam")
    next(t for t in at.text_input if t.label.startswith("Why")).input("A small team this week")
    choose(at, 1)
    assert not at.exception
    saved = decide.history(decide.read(board.LOG))
    assert len(saved) == 1 and saved[0]["who"] == "Sam" and saved[0]["low"] <= saved[0]["high"]
    next(n for n in at.number_input if n.label.startswith("What it really")).set_value(1234.0)
    next(b for b in at.button if b.label == "Save the result").click().run()
    assert not at.exception and decide.history(decide.read(board.LOG))[0]["result"] == 1234.0


def test_every_slider_can_go_to_both_ends_and_back_to_the_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(board, "LOG", tmp_path / "choices.jsonl")
    at = AppTest.from_file(APP, default_timeout=180).run()
    keys = [s.key for s in at.slider if str(s.key).startswith("guess|")]
    for end in ("min", "max"):
        for key in keys:
            slider = at.slider(key=key)
            slider.set_value(getattr(slider, end))
        at.run()
        assert not at.exception, [e.value for e in at.exception]
    at.button(key="clear-guesses").click().run()
    assert not at.exception and not [b for b in at.button if b.key == "clear-guesses"]


def test_a_test_result_can_be_entered(tmp_path, monkeypatch):
    monkeypatch.setattr(board, "LOG", tmp_path / "choices.jsonl")
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.button(key="use-test").click().run()
    assert not at.exception and [s for s in at.slider if s.disabled and str(s.key).startswith("guess|")]


def test_on_shared_hosting_decisions_stay_with_the_visitor(tmp_path, monkeypatch):
    monkeypatch.setattr(board, "LOG", tmp_path / "choices.jsonl")
    monkeypatch.setattr(board, "_shared_copy", lambda: True)
    at = AppTest.from_file(APP, default_timeout=180).run()
    next(t for t in at.text_input if t.label == "Your name").input("Sam")
    next(t for t in at.text_input if t.label.startswith("Why")).input("A small team this week")
    choose(at, 1)
    assert not at.exception and len(at.session_state["decisions"]) == 1 and not board.LOG.exists()
