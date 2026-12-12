"""Critic-divergence analysis helpers (Report §4.6.2-4.6.3): onsets of the value-loss growth, metric departures,
and the hypothesis checks on the stored long-training runs. Reads stored files only; nothing here trains."""

import csv
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.viz import report_data as R

# Definitions:
#   rolling median   centred, 21 updates, window shrinks at the ends (`report_data.rolling_median`)
#   onset            first step from which the rolling median stays above the threshold to the end (`report_data.onset`)
#   first_above      first step with the rolling median above the threshold
#   first_sustained  first step from which the rolling median stays above the threshold for >= min_span steps
#   departure        first step after `after` from which a metric's rolling median stays outside the run's own
#                    [min, max] over [ref_lo, ref_hi] for >= min_span steps; with its direction (+1 above, -1 below)

WINDOW = 21
THRESHOLD = 1.0
THRESHOLD_SENS = 0.3
ROLES = ("carrier", "picker")
RUN_KEYS = tuple((lrn, c, s) for lrn in ("IPPO", "MAPPO") for c in ("A", "B") for s in range(5))


def run_dir(results: str, learner: str, cond: str, seed: int) -> str:
    return os.path.join(results, "e2", learner.lower(), f"{cond}_seed{seed}_20000000")


def read_csv_columns(path: str) -> Dict[str, np.ndarray]:
    """All columns of a train.csv / eval.csv as float arrays (steps as int)."""
    with open(path, newline="") as f:
        recs = list(csv.DictReader(f))
    if not recs:
        raise ValueError(f"{path}: empty")
    out = {k: np.array([float(r[k]) for r in recs]) for k in recs[0]}
    out["steps"] = out["steps"].astype(np.int64)
    if np.any(np.diff(out["steps"]) <= 0):
        raise ValueError(f"{path}: steps not increasing")
    return out


def first_above(steps: np.ndarray, sm: np.ndarray, threshold: float) -> Optional[int]:
    idx = np.flatnonzero(sm > threshold)
    return int(steps[idx[0]]) if len(idx) else None


def _runs(flags: np.ndarray) -> List[Tuple[int, int]]:
    """(start, end_inclusive) index pairs of the True runs in a boolean array."""
    out, i, n = [], 0, len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j + 1 < n and flags[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def first_sustained(steps: np.ndarray, flags: np.ndarray, min_span: int) -> Optional[int]:
    """First step of a True run lasting >= min_span steps (a run that reaches the last row counts if it spans
    >= min_span too; a run reaching the end of training shorter than min_span does not count)."""
    for a, b in _runs(np.asarray(flags, bool)):
        if steps[b] - steps[a] >= min_span:
            return int(steps[a])
    return None


def onsets(steps: np.ndarray, values: np.ndarray, window: int = WINDOW) -> Dict[str, Optional[int]]:
    sm = R.rolling_median(values, window)
    return dict(
        onset=R.onset(steps, sm, THRESHOLD),
        first_above=first_above(steps, sm, THRESHOLD),
        sustained_1M=first_sustained(steps, sm > THRESHOLD, 1_000_000),
        onset_sens=R.onset(steps, sm, THRESHOLD_SENS),
        first_above_sens=first_above(steps, sm, THRESHOLD_SENS),
        max_rolling=float(sm.max()),
        median_2M=float(np.median(sm[steps <= 2_000_000])),
    )


def run_onset(role_onsets: Dict[str, Optional[int]]) -> Optional[int]:
    """The earlier of the roles' primary onsets (None if no role diverges)."""
    vals = [v for v in role_onsets.values() if v is not None]
    return min(vals) if vals else None


def departure(steps: np.ndarray, sm: np.ndarray, ref_lo: int = 2_000_000, ref_hi: int = 5_000_000,
              after: int = 5_000_000, min_span: int = 500_000) -> Tuple[Optional[int], int]:
    """(step, direction): first step > `after` from which `sm` stays outside its own [min, max] over
    [ref_lo, ref_hi] for >= min_span steps; direction +1 = above the band, -1 = below; (None, 0) if never."""
    ref = sm[(steps >= ref_lo) & (steps <= ref_hi)]
    if len(ref) == 0:
        raise ValueError("no reference window")
    lo, hi = float(ref.min()), float(ref.max())
    late = steps > after
    cands = []
    for direction, flags in ((+1, sm > hi), (-1, sm < lo)):
        s = first_sustained(steps, flags & late, min_span)
        if s is not None:
            cands.append((s, direction))
    return min(cands) if cands else (None, 0)


def window_value(steps: np.ndarray, sm: np.ndarray, lo: float, hi: float) -> float:
    """Median of the smoothed series over lo < step <= hi (nan if the window is empty or outside training)."""
    sel = (steps > lo) & (steps <= hi)
    return float(np.median(sm[sel])) if sel.any() else float("nan")


def relation(dep: Optional[int], onset: Optional[int], margin: int = 250_000) -> str:
    """'before' / 'after' / 'same' (within the margin) / 'none' (no departure) for H3."""
    if dep is None:
        return "none"
    if onset is None:
        return "no-onset"
    if dep <= onset - margin:
        return "before"
    if dep >= onset + margin:
        return "after"
    return "same"


def h3_reading(a_relations: Sequence[Dict[Tuple[str, str, int], str]],
               b_departures: Sequence[Dict[Tuple[str, str, int], bool]]) -> str:
    """H3 rule. a_relations: per IPPO-A run, {(metric, role, direction): relation}; the H3 metrics are entropy
    (direction -1) and wait_frac (either direction). b_departures: per IPPO-B run, {(metric, role, direction): occurred
    during 5-20M}. Supported if >= 4 A runs have an H3 departure 'before' their onset that does not occur in >= 4 B runs;
    not supported if >= 4 A runs have no such departure (none before the onset, or only ones that >= 4 B runs share)."""
    def h3_key(k):
        metric, _, direction = k
        return metric == "wait_frac" or (metric == "entropy" and direction == -1)

    common_in_b = {k for k in set().union(*b_departures) if sum(d.get(k, False) for d in b_departures) >= 4}
    n_before_specific = sum(any(v == "before" and h3_key(k) and k not in common_in_b for k, v in rel.items())
                            for rel in a_relations)
    if n_before_specific >= 4:
        return "supported"
    if len(a_relations) - n_before_specific >= 4:  # no such departure before the onset, or only ones B shares
        return "not supported"
    return "cannot judge"


# ============================================================================= parts (b), (c), (e)
STRICT_HI = 200.0  # 2 / (1 - gamma): at most two deliveries per step (two carriers)
CHECKPOINTS = (2_000_000, 5_000_000, 10_000_000, 20_000_000)
OUT_FRAC = 0.05  # "outside a range" = at least 5% of the values
H1_MAJORITY = 0.5  # H1 support needs a majority of decision V outside [0, 200]
TIME_BINS = ((0.0, 0.5), (0.5, 0.9), (0.9, 1.0 + 1e-9))
CARRIER_TYPES = ("single", "w_check_load", "w_check_unload", "request", "deliver", "return")
PICKER_TYPES = ("single", "w_check", "choose")
TEAMMATE_CARRIER = ("w_check_load", "w_check_unload", "request")


def outside(x: np.ndarray, lo: float = 0.0, hi: float = STRICT_HI) -> np.ndarray:
    x = np.asarray(x, float)
    return (x < lo) | (x > hi)


def dist_outside(x: np.ndarray, lo: float = 0.0, hi: float = STRICT_HI) -> np.ndarray:
    x = np.asarray(x, float)
    return np.maximum(0.0, np.maximum(lo - x, x - hi))


def side(x: np.ndarray, lo: float = 0.0, hi: float = STRICT_HI) -> np.ndarray:
    """-1 below lo, +1 above hi, 0 inside."""
    x = np.asarray(x, float)
    return np.where(x < lo, -1, np.where(x > hi, 1, 0))


def same_side_fraction(v: np.ndarray, target: np.ndarray) -> float:
    """Among the decisions whose V is outside [0, 200]: fraction whose target is outside on the same side."""
    sv, st = side(v), side(target)
    sel = sv != 0
    return float(np.mean(st[sel] == sv[sel])) if sel.any() else float("nan")


def explained_variance(target: np.ndarray, v: np.ndarray) -> float:
    g, v = np.asarray(target, float), np.asarray(v, float)
    var = g.var()
    return float(1.0 - (g - v).var() / var) if var > 0 else float("nan")


def mc_returns(rewards, taus, gamma: float, bootstrap: float) -> np.ndarray:
    """lambda = 1 returns of one agent's transitions (time order) bootstrapped at T with `bootstrap`
    (V(o_T) for G, 0 for G_lo); same recursion as `critic_ev.mc_returns`."""
    out = np.zeros(len(rewards))
    g = bootstrap
    for k in reversed(range(len(rewards))):
        g = rewards[k] + gamma ** taus[k] * g
        out[k] = g
    return out


def error_ratio(err2: np.ndarray, in_group: np.ndarray) -> float:
    """(share of the total squared error in the group) / (share of decisions in the group); nan if undefined."""
    err2, g = np.asarray(err2, float), np.asarray(in_group, bool)
    if err2.sum() <= 0 or not g.any():
        return float("nan")
    return float((err2[g].sum() / err2.sum()) / g.mean())


def time_bin_stats(t_frac: np.ndarray, err2: np.ndarray) -> List[Dict[str, float]]:
    """Per t/T bin [0,.5), [.5,.9), [.9,1]: n, mean squared error, share of error, share of decisions."""
    t_frac, err2 = np.asarray(t_frac, float), np.asarray(err2, float)
    tot = err2.sum()
    out = []
    for lo, hi in TIME_BINS:
        sel = (t_frac >= lo) & (t_frac < hi)
        out.append(dict(n=int(sel.sum()), mse=float(err2[sel].mean()) if sel.any() else float("nan"),
                        err_share=float(err2[sel].sum() / tot) if tot > 0 else float("nan"),
                        n_share=float(sel.mean())))
    return out


def concentrated_late(bins: List[Dict[str, float]]) -> bool:
    """H5 concentration: the last bin has the largest mean squared error and error share >= 2 x decision share."""
    mses = [b["mse"] for b in bins]
    last = bins[-1]
    return bool(last["n"] > 0 and np.nanargmax(mses) == len(bins) - 1 and last["err_share"] >= 2 * last["n_share"])


def checkpoint_split(onset: int, points: Sequence[int] = CHECKPOINTS) -> Tuple[Optional[int], Optional[int]]:
    """(c0, c1): last checkpoint below the onset and first above it."""
    below = [p for p in points if p < onset]
    above = [p for p in points if p > onset]
    return (max(below) if below else None), (min(above) if above else None)


def reading(statuses: Sequence[str]) -> str:
    """Counting over runs: 'supported' if >= 4 runs support, 'not supported' if >= 4 go against, else 'cannot judge'."""
    if sum(s == "support" for s in statuses) >= 4:
        return "supported"
    if sum(s == "against" for s in statuses) >= 4:
        return "not supported"
    return "cannot judge"


def h1_run(stats: Dict[int, Dict], onset: int, u: float) -> str:
    """stats: checkpoint -> dict(v, gae, g_lo) arrays for one role of one run (H1 per-run rule).
    Support needs more than half of the decision V outside [0, 200] at c1."""
    c0, c1 = checkpoint_split(onset)
    s1 = stats[c1]
    v, gae, glo = (np.asarray(s1[k], float) for k in ("v", "gae", "g_lo"))
    f_v, f_t = outside(v).mean(), outside(gae).mean()
    post = [c for c in CHECKPOINTS if c > onset]
    if all(outside(stats[c]["v"]).mean() <= 0.05 and outside(stats[c]["v"], 0.0, u).mean() <= 0.05
           for c in post):  # inside both ranges for >= 95% of decisions at every post-onset checkpoint
        return "against"
    if f_v >= OUT_FRAC and f_t < OUT_FRAC:
        return "against"
    glo0 = float(np.mean(stats[c0]["g_lo"]))
    stable = abs(float(glo.mean()) - glo0) < 0.1 * float(np.mean(np.abs(v - glo)))
    if f_v > H1_MAJORITY and f_t >= OUT_FRAC and same_side_fraction(v, gae) >= 0.8 and stable:
        return "support"
    return "neither"


def h2_run(ev_a: float, ev_b: float, ratio_a: float, ratio_b: float) -> str:
    if ev_a < ev_b and ratio_a > 1 and ratio_a > ratio_b:
        return "support"
    if ev_a >= ev_b or ratio_a <= ratio_b:
        return "against"
    return "neither"


def h5_run(stats: Dict[int, Dict], onset: int) -> str:
    """stats: checkpoint -> dict(v, v_T, t_frac, gae) for one role of one run (H5 per-run rule)."""
    _, c1 = checkpoint_split(onset)
    out_v = {c: outside(stats[c]["v"]).mean() >= OUT_FRAC for c in CHECKPOINTS}
    out_t = {c: outside(stats[c]["v_T"]).mean() >= OUT_FRAC for c in CHECKPOINTS}
    if not any(out_t.values()) and any(out_v.values()):
        return "against"
    first_v = next((c for c in CHECKPOINTS if out_v[c]), None)
    first_t = next((c for c in CHECKPOINTS if out_t[c]), None)
    earlier = first_t is not None and (first_v is None or first_t < first_v)
    s1 = stats[c1]
    v, vt = np.asarray(s1["v"], float), np.asarray(s1["v_T"], float)
    severe = (outside(vt).mean() > outside(v).mean()
              or np.median(dist_outside(vt)) > np.median(dist_outside(v)))
    err2 = (v - np.asarray(s1["gae"], float)) ** 2
    conc = concentrated_late(time_bin_stats(s1["t_frac"], err2))
    if (earlier or severe) and conc:
        return "support"
    return "neither"


def h4_reading(ratios_a: Dict[Tuple[str, int], List[float]], ratios_b: Dict[Tuple[str, int], List[float]],
               inputs_in_range: bool) -> str:
    """ratios_a: (layer, checkpoint) -> norm ratios to 2M of the IPPO-A runs for which the checkpoint is pre-onset;
    ratios_b: (layer, checkpoint) -> ratios of the 5 IPPO-B runs (H4 rule)."""
    if not inputs_in_range:
        return "supported"
    for key, ra in ratios_a.items():
        if len(ra) >= 4 and sum(r > 3 for r in ra) >= 4 and sum(r <= 3 for r in ratios_b[key]) >= 4:
            return "supported"
    if all(r <= 3 for ra in ratios_a.values() for r in ra):
        return "not supported"
    return "cannot judge"
