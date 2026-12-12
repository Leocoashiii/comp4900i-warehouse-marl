"""Training-budget rule (Report §4.2): from the A and B validation curves of a 2x10^6 trial (run seed 0), compare
the mean over 0.8/0.9/1.0x10^6 with the mean over 1.8/1.9/2.0x10^6; if either condition's late window is more
than 0.5 deliveries above its early window, the main runs use 2x10^6 steps, otherwise 10^6."""

import csv
from typing import Dict, Sequence

BASE = 1_000_000
EXTENDED = 2_000_000
EARLY_WINDOW = (800_000, 900_000, 1_000_000)
LATE_WINDOW = (1_800_000, 1_900_000, 2_000_000)
THRESHOLD = 0.5
COLUMN = "sample/deliveries_mean"  # the stochastic column decides


def read_curve(eval_csv: str, column: str = COLUMN) -> Dict[int, float]:
    with open(eval_csv) as f:
        return {int(r["steps"]): float(r[column]) for r in csv.DictReader(f)}


def window_mean(curve: Dict[int, float], window: Sequence[int]) -> float:
    # means of 20 integer counts: round away float noise so a gap of exactly 0.5 is not "more than"
    return round(sum(curve[s] for s in window) / len(window), 6)


def budget_decision(curves: Dict[str, Dict[int, float]], early: Sequence[int] = EARLY_WINDOW,
                    late: Sequence[int] = LATE_WINDOW, base: int = BASE, extended: int = EXTENDED,
                    threshold: float = THRESHOLD) -> Dict:
    """curves: {"A": {steps: mean}, "B": {...}}. Returns per-condition window means and gaps, and the budget."""
    windows, gaps = {}, {}
    for name, curve in curves.items():
        missing = [s for s in (*early, *late) if s not in curve]
        if missing:
            raise ValueError(f"curve {name} has no evaluation at {missing} (the rule needs all six points)")
        e, l = window_mean(curve, early), window_mean(curve, late)
        windows[name] = {"early": e, "late": l}
        gaps[name] = round(l - e, 6)
    extend = any(g > threshold for g in gaps.values())
    return {"windows": windows, "gaps": gaps, "extend": extend, "budget": extended if extend else base}
