"""Voice of customer: sort messages by topic, send unsure ones to a person, rank topics and spot sudden rises."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd

from agent.common import DataError, require

NAME = "Voice of Customer"
TOPICS = {"sizing": "Product team", "delivery": "Fulfilment team", "quality": "Sourcing team",
          "returns": "Customer care", "price": "Pricing team"}
COLUMNS = ("message_id", "week", "text", "order_value", "label")
SPIKE = 2.5
PHRASES = {
    "sizing": ["runs small", "too tight across the toes", "had to go up a size", "the fit is loose at the heel",
               "size chart is wrong", "narrow for a wide foot"],
    "delivery": ["arrived late", "tracking never updated", "the box never showed up", "pickup was not ready at the store",
                 "shipped to the wrong address", "waited ten days"],
    "quality": ["sole came apart", "stitching is coming undone", "leather cracked after a week", "heel wore through",
                "leaked in light rain", "lace eyelet broke"],
    "returns": ["refund has not arrived", "return label would not print", "store would not take it back",
                "still waiting for my money", "exchange was refused", "charged a restocking fee"],
    "price": ["cheaper elsewhere", "coupon did not apply", "price dropped the next day", "too expensive for what it is",
              "charged more than the tag", "sale price was not honoured"],
}
OPENERS = ["Hi,", "Honestly", "Very disappointed:", "Just so you know,", "Ordered last week and", ""]
CLOSERS = ["please help", "not happy", "I love the brand though", "what can you do", "these shoes", ""]
VAGUE = ["not what I expected", "something went wrong with my order", "please contact me", "very unhappy with this"]


def generate(seed: int = 7, n: int = 2_400, weeks: int = 12, spike: str = "quality") -> pd.DataFrame:
    """Messages with a known topic. A rise in `spike` is planted in the last two weeks."""
    rng = np.random.default_rng(seed)
    topics = list(TOPICS)
    rows = []
    for i in range(n):
        week = int(rng.integers(1, weeks + 1))
        weight = np.ones(len(topics))
        if spike and week > weeks - 2:
            weight[topics.index(spike)] = 3.0
        topic = str(rng.choice(topics, p=weight / weight.sum()))
        roll = rng.random()
        if roll < 0.08:
            body = str(rng.choice(VAGUE))
        else:
            body = str(rng.choice(PHRASES[topic]))
            if roll > 0.82:  # a second complaint, so topics overlap
                other = str(rng.choice([t for t in topics if t != topic]))
                body += " and also " + str(rng.choice(PHRASES[other]))
        text = " ".join(x for x in (str(rng.choice(OPENERS)), body, str(rng.choice(CLOSERS))) if x)
        rows.append((f"M{i:05d}", week, text, round(float(rng.uniform(40, 220)), 2), topic))
    out = pd.DataFrame(rows, columns=[*COLUMNS[:4], "true_topic"])
    # only a sample has been labelled by a person; that is all the classifier learns from
    out["label"] = np.where(rng.random(n) < 0.2, out["true_topic"], "")
    return out


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z']+", str(text).lower())
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def _train(texts, labels):
    counts = {t: Counter() for t in TOPICS}
    for text, label in zip(texts, labels):
        counts[label].update(_tokens(text))
    vocab = set().union(*counts.values())
    priors = Counter(labels)
    return counts, vocab, {t: math.log((priors[t] + 1) / (len(labels) + len(TOPICS))) for t in TOPICS}


def _predict(model, text) -> tuple[str, float]:
    counts, vocab, priors = model
    known = [t for t in _tokens(text) if t in vocab]
    if not known:
        return next(iter(TOPICS)), 0.0
    scores = []
    for topic in TOPICS:
        total = sum(counts[topic].values()) + 0.3 * len(vocab)
        scores.append(priors[topic] + sum(math.log((counts[topic][t] + 0.3) / total) for t in known))
    scores = np.array(scores)
    # divided by the square root of length so that long messages do not look certain just for being long
    p = np.exp((scores - scores.max()) / math.sqrt(len(known)))
    p /= p.sum()
    return list(TOPICS)[int(p.argmax())], float(p.max())


def run(frame: pd.DataFrame, confidence: float = 0.6) -> dict:
    f = frame.copy()
    if "label" in f:
        f["label"] = f["label"].fillna("")
    f = require(f, COLUMNS, ("week", "order_value"), 200)
    labelled = f[f["label"] != ""]
    if not labelled["label"].isin(TOPICS).all():
        raise DataError("label must be empty or one of " + ", ".join(TOPICS))
    if any((labelled["label"] == t).sum() < 20 for t in TOPICS):
        raise DataError("At least 20 labelled messages are needed for every topic.")
    model = _train(labelled["text"], list(labelled["label"]))
    guesses = [(label, 1.0) if label else _predict(model, text) for text, label in zip(f["text"], f["label"])]
    f["topic"] = [g[0] for g in guesses]
    f["confidence"] = [g[1] for g in guesses]
    f["needs_review"] = f["confidence"] < confidence
    routed = f[~f["needs_review"]]
    last = int(f["week"].max())
    rows = []
    for topic, owner in TOPICS.items():
        mine = routed[routed["topic"] == topic]
        by_week = mine.groupby("week").size().reindex(range(int(f["week"].min()), last + 1), fill_value=0)
        before, recent = by_week.iloc[:-2], by_week.iloc[-2:]
        usual = float(before.mean()) if len(before) else 0.0
        z = (recent.sum() - 2 * usual) / math.sqrt(max(2 * usual, 1))
        rows.append({"topic": topic, "owner": owner, "messages_all_weeks": len(mine),
                     "order_value_last_4_weeks": float(mine.loc[mine["week"] > last - 4, "order_value"].sum()),
                     "rising": bool(len(before) >= 4 and z > SPIKE)})
    table = pd.DataFrame(rows).sort_values(["rising", "order_value_last_4_weeks"], ascending=False)
    top = table.iloc[0]
    rising = ", ".join(table.loc[table["rising"], "topic"]) or "none"
    facts = [f"{len(f):,} customer messages; {int(f['needs_review'].sum()):,} need a person to sort them",
             f"Topics rising in the last 2 weeks: {rising}"]
    facts += [f"{r.topic} ({r.owner}): {r.messages_all_weeks:,} messages across all weeks; ${r.order_value_last_4_weeks:,.0f} of orders from those in the last 4 weeks"
              for r in table.itertuples()]
    return {"table": table, "messages": f, "facts": facts, "item": f"Escalate {top['topic']} to {top['owner']}"}


def evaluate(seeds) -> list[tuple[str, str]]:
    accuracy, review, found, false = [], [], 0, 0
    for i, seed in enumerate(seeds):
        topic = list(TOPICS)[i % len(TOPICS)]
        r = run(generate(seed, spike=topic))
        m = r["messages"]
        auto = m[~m["needs_review"] & (m["label"] == "")]
        accuracy.append(float((auto["topic"] == auto["true_topic"]).mean()))
        review.append(float(m["needs_review"].mean()))
        rising = set(r["table"].loc[r["table"]["rising"], "topic"])
        found += topic in rising
        false += bool(rising - {topic})
    n = len(accuracy)
    return [("Accuracy on messages sorted automatically", f"{np.mean(accuracy):.0%}"),
            ("Messages sent to a person", f"{np.mean(review):.0%}"),
            ("Planted rise detected", f"{found} of {n}"), ("Runs with a false rise", f"{false} of {n}")]
