"""Headroom pilot (Report §4.1): settings S0-S2, headroom H = scripted-B - scripted-A, and the selection rule
(H / scripted-A >= 0.17 and heuristic >= 10 deliveries per episode; values rounded to 6 decimals)."""

from typing import Dict, List, Optional, Sequence

import numpy as np

from src.agents.test_eval import one_sample_t

# name -> (n_carriers, n_pickers, R values)
SETTINGS = {
    "S0": (2, 1, (2,)),
    "S1": (2, 2, (2, 3)),
    "S2": (3, 2, (2, 3)),
}
CONTROL = "S0"
AUTO_SETTING = "S1"  # the only setting that can be chosen without a discussion
REL_THRESHOLD = 0.17
HEURISTIC_MIN = 10.0


def headroom(seeds: Sequence[int], heuristic: Dict[int, float], scripted_a: Dict[int, float],
             scripted_b: Dict[int, float]) -> Dict:
    """Per-episode deliveries keyed by episode seed (all three on the same seeds). Returns the headroom numbers."""
    seeds = list(seeds)
    for name, d in (("heuristic", heuristic), ("scripted-A", scripted_a), ("scripted-B", scripted_b)):
        if sorted(d) != sorted(seeds):
            raise ValueError(f"{name} episodes do not match the seeds")
    a = np.array([scripted_a[s] for s in seeds], float)
    b = np.array([scripted_b[s] for s in seeds], float)
    h = np.array([heuristic[s] for s in seeds], float)
    mean_a, mean_b, mean_h = float(a.mean()), float(b.mean()), float(h.mean())
    H = mean_b - mean_a
    paired = one_sample_t(b - a)  # descriptive only
    return dict(n=len(seeds), heuristic=mean_h, scripted_a=mean_a, scripted_b=mean_b, H=H,
                relative=H / mean_a if mean_a > 0 else None, heuristic_minus_a=mean_h - mean_a,
                H_ci=paired["ci"], H_p=paired["p"])


def qualifies(row: Dict, rel_threshold: float = REL_THRESHOLD, heuristic_min: float = HEURISTIC_MIN) -> bool:
    if row["relative"] is None:
        return False
    rel = round(row["H"] / row["scripted_a"], 6)
    return rel >= round(rel_threshold, 6) and round(row["heuristic"], 6) >= round(heuristic_min, 6)


def select(rows: List[Dict], **kw) -> Dict:
    """rows: dicts with setting, R, n_agents and the headroom() fields. Returns the selection outcome.

    Only S1 can be chosen automatically. If no S1 row qualifies, the outcome is `discuss`, whether or not an S2 row
    qualifies; neither S2 nor "no switch" is concluded automatically.
    """
    candidates = [r for r in rows if r["setting"] != CONTROL]
    passing = [r for r in candidates if qualifies(r, **kw)]
    s1 = [r for r in passing if r["setting"] == AUTO_SETTING]
    winner: Optional[Dict] = min(s1, key=lambda r: (r["n_agents"], r["R"])) if s1 else None
    return dict(qualifying=[(r["setting"], r["R"]) for r in passing],
                choice=None if winner is None else (winner["setting"], winner["R"]),
                switch=winner is not None,
                outcome="switch" if winner is not None else "discuss")
