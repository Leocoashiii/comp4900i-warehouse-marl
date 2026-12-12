"""Numbers for the report figures (Report Figures 2-4, via scripts/plot_report_figures.py), read from report/data
(and, for the value-loss and secondary-metric panels, from the raw results/, not in the repository) and
cross-checked against the stored summary tables; any difference raises DataMismatch."""

import csv
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SEEDS = (0, 1, 2, 3, 4)
POINTS = (2_000_000, 5_000_000, 10_000_000, 20_000_000)
LEARNERS = ("IPPO", "MAPPO")
CONDITIONS = ("A", "B")
SECONDARY = ("duplicate_fraction", "waiting_per_delivery", "return_delay_mean", "clashes")
REFERENCES = ("heuristic", "scripted-A", "scripted-B")
TOL = 1e-6


class DataMismatch(RuntimeError):
    pass


def _json(path: str) -> Dict:
    with open(path) as f:
        return json.load(f)


def _close(a: float, b: float, what: str, tol: float = TOL) -> None:
    if not abs(a - b) <= tol * max(1.0, abs(b)):
        raise DataMismatch(f"{what}: computed {a!r} vs registered {b!r}")


def _seed_values(d: Dict) -> List[float]:
    """{"0": x, ...} -> values in run-seed order 0-4."""
    if sorted(int(k) for k in d) != list(SEEDS):
        raise DataMismatch(f"expected run seeds 0-4, got {sorted(d)}")
    return [float(d[str(s)]) for s in SEEDS]


# ----------------------------------------------------------------------------- figure 1: validation curves
def validation_curves(data: str = "report/data") -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """"IPPO-A" etc. -> (steps, deliveries[seed, point]) of `sample/deliveries_mean` on the validation seeds."""
    out = {}
    for learner in LEARNERS:
        for cond in CONDITIONS:
            steps_ref, rows = None, []
            for s in SEEDS:
                path = os.path.join(data, "e2", learner.lower(), f"{cond}_seed{s}_20000000", "eval.csv")
                with open(path) as f:
                    recs = list(csv.DictReader(f))
                steps = np.array([int(r["steps"]) for r in recs])
                if steps_ref is not None and not np.array_equal(steps, steps_ref):
                    raise DataMismatch(f"{path}: validation steps differ between seeds")
                steps_ref = steps
                rows.append([float(r["sample/deliveries_mean"]) for r in recs])
            if steps_ref[-1] != 20_000_000:
                raise DataMismatch(f"{learner}-{cond}: curve ends at {steps_ref[-1]}")
            out[f"{learner}-{cond}"] = (steps_ref, np.array(rows))
    return out


# ----------------------------------------------------------------------------- references
def references(data: str = "report/data") -> Dict[str, Dict[str, float]]:
    """Reference policies on the test seeds 20000-20099: name -> {metric: mean over 100 episodes}."""
    table = _json(os.path.join(data, "test", "summary.json"))["table"]
    return {name: {k: v["mean"] for k, v in table[name].items() if isinstance(v, dict) and "mean" in v}
            for name in REFERENCES}


# ----------------------------------------------------------------------------- figure 2: test vs training amount
def test_points(data: str = "report/data") -> Dict[str, Dict[int, List[float]]]:
    """"IPPO-A" etc. -> point -> 5 per-seed test means (`sample`, 100 test episodes each)."""
    s = _json(os.path.join(data, "e2_test", "summary.json"))
    out: Dict[str, Dict[int, List[float]]] = {}
    for learner in LEARNERS:
        for cond in CONDITIONS:
            key = f"{learner}-{cond}"
            out[key] = {}
            for p in POINTS:
                vals = _seed_values(s["per_point"][learner][str(p)]["b_vs_a"][cond])
                reg = s["points_table"]["sample"][key][str(p)]
                _close(float(np.mean(vals)), reg["mean"], f"{key} {p} mean")
                _close(float(np.std(vals, ddof=1)), reg["sd"], f"{key} {p} sd")
                out[key][p] = vals
    return out


# ----------------------------------------------------------------------------- figure 4: 2M budget
def budget_2m(data: str = "report/data") -> Tuple[Dict[str, List[float]], List[Dict]]:
    """Per-seed test deliveries at 2x10^6 (IPPO-A, E1, IPPO-B, MAPPO-A, MAPPO-B) and the registered Welch
    differences with 95% CIs (label, diff, lo, hi, source)."""
    test = _json(os.path.join(data, "test", "summary.json"))
    e1 = _json(os.path.join(data, "e1_test", "summary.json"))
    mappo = _json(os.path.join(data, "mappo_test", "summary.json"))
    e2 = _json(os.path.join(data, "e2_test", "summary.json"))
    c1 = test["comparison_1_B_vs_A"]
    groups = {"IPPO-A": _seed_values(c1["A"]), "E1": _seed_values(e1["E1"]), "IPPO-B": _seed_values(c1["B"]),
              "MAPPO-A": _seed_values(mappo["comparison_a_B_vs_A"]["A"]),
              "MAPPO-B": _seed_values(mappo["comparison_a_B_vs_A"]["B"])}
    # the same models appear in several summaries: they must agree
    for name, vals in (("IPPO-A", _seed_values(e1["IPPO_A"])), ("IPPO-B", _seed_values(e1["IPPO_B"])),
                       ("IPPO-A", _seed_values(mappo["comparison_b_deliveries"]["IPPO_A"])),
                       ("MAPPO-A", _seed_values(mappo["comparison_b_deliveries"]["MAPPO_A"]))):
        for a, b in zip(vals, groups[name]):
            _close(a, b, f"{name} across summaries")
    for learner in LEARNERS:
        for cond in CONDITIONS:
            vals = _seed_values(e2["per_point"][learner]["2000000"]["b_vs_a"][cond])
            for a, b in zip(vals, groups[f"{learner}-{cond}"]):
                _close(a, b, f"{learner}-{cond} 2M: E2 vs main/MAPPO runs")
    _close(float(np.mean(groups["IPPO-A"])), test["table"]["IPPO-A sample"]["deliveries"]["mean"], "IPPO-A table")
    _close(float(np.mean(groups["IPPO-B"])), test["table"]["IPPO-B sample"]["deliveries"]["mean"], "IPPO-B table")

    def ci(label, w, source, main=False):
        _close(w["ci"][0] + w["ci"][1], 2 * w["diff"], f"{label}: CI centred on diff")
        return {"label": label, "diff": w["diff"], "lo": w["ci"][0], "hi": w["ci"][1], "p": w["p"],
                "source": source, "main": main}

    diffs = [ci("IPPO: B − A", c1["welch"], "primary", main=True),
             ci("IPPO-B − E1", e1["ippo_b_minus_e1"]["welch"], "exploratory"),
             ci("E1 − IPPO-A", e1["e1_minus_ippo_a"]["welch"], "exploratory"),
             ci("MAPPO: B − A", mappo["comparison_a_B_vs_A"]["welch"], "exploratory"),
             ci("MAPPO-A − IPPO-A", mappo["comparison_b_deliveries"]["welch"], "exploratory")]
    for d, (x, y) in zip(diffs, (("IPPO-B", "IPPO-A"), ("IPPO-B", "E1"), ("E1", "IPPO-A"), ("MAPPO-B", "MAPPO-A"),
                                 ("MAPPO-A", "IPPO-A"))):
        _close(float(np.mean(groups[x]) - np.mean(groups[y])), d["diff"], f"{d['label']} diff")
    return groups, diffs


# ----------------------------------------------------------------------------- figure 3: carrier value loss
def value_loss(results: str = "results", column: str = "carrier/value_loss"
               ) -> Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]]:
    """"IPPO-A" etc. -> run seed -> (steps, value loss per update) from train.csv (not backed up; results/ only)."""
    out: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {}
    for learner in LEARNERS:
        for cond in CONDITIONS:
            out[f"{learner}-{cond}"] = {}
            for s in SEEDS:
                path = os.path.join(results, "e2", learner.lower(), f"{cond}_seed{s}_20000000", "train.csv")
                with open(path) as f:
                    recs = list(csv.DictReader(f))
                steps = np.array([int(r["steps"]) for r in recs])
                vals = np.array([float(r[column]) for r in recs])
                if steps[-1] < 20_000_000 or np.any(np.diff(steps) <= 0):
                    raise DataMismatch(f"{path}: steps not increasing to 2e7")
                out[f"{learner}-{cond}"][s] = (steps, vals)
    return out


def rolling_median(x: np.ndarray, window: int = 21) -> np.ndarray:
    """Centred rolling median; the window shrinks at the ends (no padding values are invented)."""
    h = window // 2
    return np.array([np.median(x[max(0, i - h):i + h + 1]) for i in range(len(x))])


# ----------------------------------------------------------------------------- figure 5: headroom pilot
HEADROOM_SETTINGS = (("S0", 2), ("S1", 2), ("S1", 3), ("S2", 2), ("S2", 3))


def headroom(results: str = "results") -> Dict[Tuple[str, int], Dict[str, Tuple[float, float, int]]]:
    """(setting, R) -> reference name -> (mean deliveries, SD, episodes) on the pilot seeds."""
    s = _json(os.path.join(results, "headroom", "summary.json"))
    out = {}
    for setting, r in HEADROOM_SETTINGS:
        out[(setting, r)] = {}
        for name in REFERENCES:
            c = s["configs"][f"{setting} {name} R={r}"]
            out[(setting, r)][name] = (float(c["deliveries"][0]), float(c["deliveries"][1]), int(c["episodes"]))
    for h in s["headroom"]:  # the registered H table agrees with the configs
        row = out[(h["setting"], h["R"])]
        _close(row["heuristic"][0], h["heuristic"], f"headroom {h['setting']} R={h['R']} heuristic")
        _close(row["scripted-A"][0], h["scripted_a"], f"headroom {h['setting']} R={h['R']} scripted-A")
        _close(row["scripted-B"][0], h["scripted_b"], f"headroom {h['setting']} R={h['R']} scripted-B")
    return out


# ----------------------------------------------------------------------------- figure 6: secondary metrics
def _record_file(results: str, learner: str, cond: str, seed: int, point: int) -> str:
    if point == 20_000_000:
        return os.path.join(results, "e2_test", "runs", f"{learner}_{cond}_seed{seed}_{point}.jsonl")
    if point == 2_000_000:
        sub = "test" if learner == "IPPO" else "mappo_test"
        return os.path.join(results, sub, "runs", f"{cond}_seed{seed}_{point}.jsonl")
    raise ValueError(point)


def run_metric_means(path: str, metrics: Sequence[str], mode: str = "sample") -> Dict[str, float]:
    """Run-level value of each metric over the run's stored test episodes of one mode, computed as the evaluation
    summaries do (`test_eval.episode_summary`): mean over episodes (None skipped), except duplicate_fraction, which
    is pooled (sum of duplicate choices / sum of request choices)."""
    vals: Dict[str, List[float]] = {m: [] for m in metrics}
    num = den = n = 0
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("mode") != mode:
                continue
            n += 1
            num += r.get("duplicate_choices", 0)
            den += r.get("request_choices", 0)
            for m in metrics:
                v = r.get(m)
                if v is not None:
                    vals[m].append(float(v))
    if n != 100:
        raise DataMismatch(f"{path}: {n} {mode} episodes, expected 100")
    out = {m: float(np.mean(v)) for m, v in vals.items()}
    if "duplicate_fraction" in out:
        out["duplicate_fraction"] = num / den
    return out


def secondary(results: str = "results", data: str = "report/data",
              metrics: Sequence[str] = SECONDARY) -> Dict[str, Dict[int, Dict[str, List[float]]]]:
    """"IPPO-A" etc. -> point (2M, 20M) -> metric -> 5 per-seed means; seed means checked against the registered
    tables (2M: test / mappo_test summary.json, 20M: e2_test summary.json `table_last`)."""
    tables = {(2_000_000, "IPPO"): _json(os.path.join(data, "test", "summary.json"))["table"],
              (2_000_000, "MAPPO"): _json(os.path.join(data, "mappo_test", "summary.json"))["table"],
              (20_000_000, None): _json(os.path.join(data, "e2_test", "summary.json"))["table_last"]}
    out: Dict[str, Dict[int, Dict[str, List[float]]]] = {}
    for learner in LEARNERS:
        for cond in CONDITIONS:
            key = f"{learner}-{cond}"
            out[key] = {}
            for p in (2_000_000, 20_000_000):
                per_seed = [run_metric_means(_record_file(results, learner, cond, s, p), metrics) for s in SEEDS]
                out[key][p] = {m: [r[m] for r in per_seed] for m in metrics}
                table = tables[(p, learner if p == 2_000_000 else None)]
                reg = table[f"{key} sample"]
                for m in metrics:
                    _close(float(np.mean(out[key][p][m])), reg[m]["mean"], f"{key} {p} {m}", tol=1e-9)
    return out


# ----------------------------------------------------------------------------- figure data files
def write_csv(path: str, header: Sequence[str], rows: Sequence[Sequence]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def onset(steps: np.ndarray, smoothed: np.ndarray, threshold: float = 1.0) -> Optional[int]:
    """First step from which the smoothed series stays above the threshold to the end (None if never)."""
    above = smoothed > threshold
    if not above[-1]:
        return None
    i = len(above) - 1
    while i > 0 and above[i - 1]:
        i -= 1
    return int(steps[i])
