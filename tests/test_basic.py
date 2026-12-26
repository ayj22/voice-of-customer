"""Basic behaviour: repeatable sample data, clear refusals, a brief without a key, and safe display of outside text."""
import pandas as pd
import pytest

from agent import common, core, ui


def test_sample_data_is_repeatable_and_not_empty():
    first, second = core.generate(3), core.generate(3)
    assert len(first) > 0
    pd.testing.assert_frame_equal(first, second)


def test_empty_data_and_missing_columns_are_refused():
    frame = core.generate(3)
    for bad in (frame.iloc[0:0], frame.drop(columns=frame.columns[0]), pd.DataFrame()):
        with pytest.raises(common.DataError):
            core.run(bad)


def test_the_brief_works_without_a_model():
    out = common.brief(None, ["Sales were 5", "Returns were 2"])
    assert out["source"] == "template" and out["headline"]


def test_outside_text_cannot_become_a_link_or_an_image():
    assert ui.md("![x](http://a.example/p.png)").startswith("!\\[x\\]")
    assert ui.md("costs $5 to $9") == "costs \\$5 to \\$9"
