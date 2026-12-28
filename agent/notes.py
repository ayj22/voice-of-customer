"""What each figure and section on the screen is, why it matters and how it helps."""
from agent.explain import md

PROBLEM = "Complaints are read late and reach the wrong team, so a rising fault is noticed after it has cost orders."

NOTES = {
    "Send to a person below this confidence": ("How sure the sorter must be before it files a message by itself.",
        "A wrong topic sends a complaint to the wrong team.",
        "Raise it for fewer mistakes and more reading by hand."),
    "Topic": ("Messages about this topic across all weeks, and the team that owns it.",
        "Rising means clearly more than in earlier weeks.",
        "Look at rising topics first."),
    "Messages per week": ("How many messages each topic gets each week.",
        "A sudden climb is often the first sign of a fault.",
        "Compare the date of the climb with what changed that week."),
    "Read a topic": ("The newest messages in one topic, in the customer's words.",
        "Numbers show that something is wrong. The words show what.",
        "Read five before you decide on a fix."),
    "Waiting for you": ("Messages the sorter was not sure about.",
        "A guess would be worse than a short wait.",
        "Pick a topic and the sorter learns from you."),
    "Weekly brief": ("A short summary of the figures on this page, in plain words.",
        "Leaders need the point first, not a chart to decode.",
        "Copy it into a message. Any figure that is not in the facts is rejected."),
}


def tip(name: str) -> str:
    """For the `help` of a Streamlit element."""
    return md(NOTES[name])
