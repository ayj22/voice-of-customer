"""Each topic's decision is sized from its own messages."""
import pytest

from agent import core, decide, decision


@pytest.fixture(scope="module")
def result():
    return core.run(core.generate(7))


def test_every_topic_can_be_decided_and_a_rising_one_is_urgent(result):
    for row in result["table"].itertuples():
        d = decision.build(result, row.topic)
        assert decide.solve(d).verdict
        assert d.due.startswith("Today") == row.rising


def test_the_count_comes_from_the_last_two_weeks(result):
    m = result["messages"]
    mine = m[(m["topic"] == "quality") & ~m["needs_review"] & (m["week"] > m["week"].max() - 2)]
    count = decision.build(result, "quality").inputs[0]
    assert count.mid == len(mine) / 2 and count.low < count.mid < count.high


def test_only_product_faults_can_stop_sales(result):
    keys = lambda topic: {c.key for c in decision.build(result, topic).choices}
    assert "stop" in keys("quality") and "stop" not in keys("delivery")
