"""What to do about one complaint topic, sized from the sorted messages."""
from __future__ import annotations

import math

from agent.decide import EDGE, Choice, Decision, Input, Test

WEEKS = 4
FIX, REPLY = 6_000.0, 4.0        # assumed cost of a fix and of one personal reply


def build(result: dict, topic: str) -> Decision:
    row = result["table"].set_index("topic").loc[topic]
    messages, owner = result["messages"], row["owner"]
    last = int(messages["week"].max())
    recent = messages[(messages["week"] > last - 2) & ~messages["needs_review"] & (messages["topic"] == topic)]
    weekly = max(len(recent), 1) / 2
    noise = EDGE * math.sqrt(max(len(recent), 1)) / 2
    order = float(messages["order_value"].mean())
    people = lambda d: WEEKS * d.count * d.silent
    harm = lambda d: d.leave * d.worth + d.refund
    replies = lambda d, n: n * (d.leave * d.worth * d.saved - REPLY)
    usual = weekly * 6 * WEEKS * REPLY
    # a fix works for about three of the four weeks
    fixed = lambda d: 0.75 * people(d) * d.fixed * harm(d) - FIX
    choices = [Choice("keep", "Keep watching", lambda d: 0.0),
               Choice("reply", "Reply to each customer personally", lambda d: replies(d, people(d)), usual, 7, "Stop any day"),
               Choice("fix", f"Fix the cause ({owner})", fixed, FIX, 14, "Hard to undo"),
               Choice("both", "Fix the cause and reply personally", lambda d: fixed(d) + replies(d, people(d) * (1 - 0.75 * d.fixed)), FIX + usual, 14, "Partly")]
    inputs = [Input("count", "Messages a week about this", max(0.0, weekly - noise), weekly, weekly + noise, "count", f"{len(recent):,} sorted messages in the last 2 weeks", 3),
              Input("silent", "Unhappy customers behind each message", 2.0, 6.0, 12.0, "decimal", floor=1.0),
              Input("leave", "Share who never buy again", 0.10, 0.25, 0.45, "share", ceiling=1.0),
              Input("worth", "Yearly profit from a customer", 0.5 * order, 0.9 * order, 1.4 * order, "money", f"Average order of ${order:,.0f} here, about 2 orders a year at 45% margin", 2),
              Input("refund", "Refund and handling per complaint", 14, 22, 32, "money"),
              Input("saved", "Won back by a personal reply", 0.12, 0.30, 0.45, "share", ceiling=1.0),
              Input("fixed", "Complaints a fix would stop", 0.35, 0.70, 0.90, "share", ceiling=1.0)]
    tests = [Test("fixed", "Try the fix on one batch or one warehouse first", 900, 7), Test("saved", "Reply to half of them and compare", 150, 14),
             Test("leave", "Check who bought again after a complaint", 400, 5), Test("silent", "Survey 300 recent customers", 600, 7)]
    if topic in ("quality", "sizing"):
        inputs.append(Input("paused", "Profit lost while sales are paused", 10_000, 30_000, 70_000, "money"))
        tests.append(Test("paused", "Add up last month's sales of the affected shoes", 50, 1))
        choices.append(Choice("stop", "Stop selling the affected shoes", lambda d: 0.95 * people(d) * harm(d) - d.paused, 0, 3, "Within a day"))
    waiting = float(messages["needs_review"].mean())
    return Decision(
        f"voice {topic}", f"What should we do about {topic} complaints?", owner,
        "Today: complaints are rising" if row["rising"] else "At the weekly review", f"over {WEEKS} weeks",
        "Keep customers and stop the cause, for less than the harm it does",
        inputs,
        choices, tests,
        [("It spreads further", {"count": 2.5, "silent": 1}), ("The fix only half works", {"fixed": -1.8}), ("It fades by itself", {"count": -2, "silent": -1}),
         ("The story reaches social media", {"silent": 1.5, "leave": 1.8})],
        ["Personal replies", "Fixing the cause", "Pausing sales"], ["New complaints", "Customers who stay"], "Profit kept",
        ["Batch quality", "social media", "delivery partners"],
        ["Safety complaints go straight to a person", f"Messages the classifier is unsure about are read by a person ({waiting:.0%} now)"],
        ["Personal replies take care time away from other queues.", "Pausing sales can leave shelves empty."],
        [f"Messages about {topic} per week", "Repeat orders from people who complained"])
