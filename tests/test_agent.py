import pytest

from agent import common, core
from agent.common import DataError


def test_planted_rise_is_found_and_unsure_messages_wait():
    r = core.run(core.generate(7, spike="delivery"))
    assert "delivery" in set(r["table"].loc[r["table"]["rising"], "topic"])
    assert r["messages"]["needs_review"].any()


def test_too_few_labels_or_unknown_labels_are_refused():
    f = core.generate(7)
    for bad in (f.assign(label=""), f.assign(label="other"), f.head(10)):
        with pytest.raises(DataError):
            core.run(bad)


class Fake:
    def __init__(self, headline):
        self.headline = headline

    def ask_json(self, *_):
        return {"headline": self.headline, "points": []}


def test_brief_rejects_invented_figures():
    assert common.brief(Fake("Sales rose 999%"), ["Sales were 5"])["source"] == "template"
    assert common.brief(Fake("Sales were 5"), ["Sales were 5"])["source"] == "model"


def test_a_decision_needs_a_name_and_a_reason_to_reject(tmp_path):
    log = tmp_path / "log.jsonl"
    for decision, who in (("approved", " "), ("rejected", "Sam")):
        with pytest.raises(ValueError):
            common.record("a", "item", decision, who, "", log)
    common.record("a", "item", "approved", "Sam", "", log)
    assert len(common.history("a", log)) == 1
