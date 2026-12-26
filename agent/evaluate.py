"""Scores the agent on many generated datasets with known answers: `python -m agent.evaluate`."""
from __future__ import annotations

import argparse
from pathlib import Path

from agent import core

OUT = Path(__file__).resolve().parent.parent / "evals" / "SCORECARD.md"


def scorecard(runs: int) -> str:
    lines = [f"# Scorecard: {runs} generated datasets", "", "| Measure | Result |", "|---|---|"]
    lines += [f"| {name} | {value} |" for name, value in core.evaluate(range(100, 100 + runs))]
    lines += ["", "This project generates its own data, so the scores show the method works under its assumptions only."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=20)
    text = scorecard(parser.parse_args().runs)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text)
    print(text)
