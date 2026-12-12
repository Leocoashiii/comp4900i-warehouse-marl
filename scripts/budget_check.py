"""Training-budget rule (Report §4.2) on the A and B validation curves of the 2x10^6 trial:
python scripts/budget_check.py <A eval.csv> <B eval.csv>"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.budget import (  # noqa: E402
    BASE, COLUMN, EARLY_WINDOW, EXTENDED, LATE_WINDOW, THRESHOLD, budget_decision, read_curve)


def _fmt(steps):
    return "/".join(f"{s / 1e6:.1f}" for s in steps) + "M"


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: budget_check.py <A eval.csv> <B eval.csv>")
    curves = {"A": read_curve(sys.argv[1]), "B": read_curve(sys.argv[2])}
    print(f"validation curve ({COLUMN}):")
    print(f"{'steps':>9}  {'A':>6}  {'B':>6}")
    for s in sorted(set(curves["A"]) | set(curves["B"])):
        a, b = curves["A"].get(s), curves["B"].get(s)
        mark = "  <- window" if s in EARLY_WINDOW + LATE_WINDOW else ""
        print(f"{s:>9}  {a if a is None else f'{a:6.2f}':>6}  {b if b is None else f'{b:6.2f}':>6}{mark}")
    d = budget_decision(curves)
    for name, g in d["gaps"].items():
        w = d["windows"][name]
        print(f"{name}: late window ({_fmt(LATE_WINDOW)}) {w['late']:.3f} minus early window ({_fmt(EARLY_WINDOW)}) "
              f"{w['early']:.3f} = {g:+.3f} (threshold {THRESHOLD}, strict >)")
    print(f"Budget rule: main runs use {d['budget']:,} steps for both A and B "
          f"({'extended' if d['extend'] else 'base'}; base {BASE:,}, extended {EXTENDED:,})")


if __name__ == "__main__":
    main()
