"""Test evaluation helpers for the critic-without-messages runs (E1, Report §4.5) and long training (E2, Report §4.6):
evaluate one saved model or checkpoint, the E1 reading rule, the validation-curve change, and test deliveries per
learner x condition x test point."""

import csv
from dataclasses import replace
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from src.agents.choice_stats import choice_summary, evaluate_with_choices
from src.agents.ippo import IPPOConfig, evaluate, load_policy, make_env

E2_POINTS = (2_000_000, 5_000_000, 10_000_000, 20_000_000)  # L_E2 = 2*10^7
E1_READINGS = {
    "critic": "supports: the messages act mainly through the critic",
    "actor": "supports: the messages act mainly through the actor",
    "both": "both channels contribute",
    "inconclusive": "inconclusive",
}


class CheckFailed(RuntimeError):
    pass


def learner_label(cfg: IPPOConfig) -> str:
    return "E1" if cfg.critic == "local_nomsg" else cfg.algo


def evaluate_model(path: str, seeds: Sequence[int], expect_steps: int, expect: Dict) -> Dict:
    """Test columns of one saved model. `expect` = config fields the run must have (e.g. critic,
    messages, run_seed); the saved `steps` must equal `expect_steps`."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["steps"] != expect_steps:
        raise CheckFailed(f"{path}: saved at step {ck['steps']}, expected {expect_steps}")
    policy, cfg = load_policy(path)
    for k, v in expect.items():
        if getattr(cfg, k) != v:
            raise CheckFailed(f"{path}: config {k} = {getattr(cfg, k)!r}, expected {v!r}")
    env = make_env(cfg)
    sample, choices = evaluate_with_choices(env, policy, seeds, greedy=False)  # == ippo.evaluate's episodes (tested)
    modes = {"sample": sample, "greedy": evaluate(env, policy, seeds, greedy=True)}
    if cfg.messages:  # same model, every message slot missing
        modes["sample_nomsg"] = evaluate(make_env(replace(cfg, messages=False)), policy, seeds, greedy=False)
    label = learner_label(cfg)
    return dict(run=f"{label}_{cfg.condition}_seed{cfg.run_seed}_{int(ck['steps'])}", learner=label,
                condition=cfg.condition, run_seed=cfg.run_seed, steps=int(ck["steps"]), path=path, modes=modes,
                choices=choices, choice_summary=choice_summary(choices))


def evaluate_job(job: Tuple) -> Dict:
    """Process-pool entry point: job = (path, seeds, expect_steps, expect)."""
    torch.set_num_threads(1)
    return evaluate_model(*job)


def same_policy(path_a: str, path_b: str) -> bool:
    a = torch.load(path_a, map_location="cpu", weights_only=False)["policy"]
    b = torch.load(path_b, map_location="cpu", weights_only=False)["policy"]
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


# ----------------------------------------------------------------------------- E1 reading
def _above0(ci) -> bool:
    return round(ci[0], 6) > 0


def _contains0(ci) -> bool:
    return round(ci[0], 6) <= 0 <= round(ci[1], 6)


def e1_reading(b_minus_e1: Dict, e1_minus_a: Dict) -> Dict:
    """E1 reading rule on the Welch 95% CIs of IPPO-B - E1 and E1 - IPPO-A.
    CI bounds are rounded to 6 decimals before the comparison with 0."""
    x, y = b_minus_e1["ci"], e1_minus_a["ci"]
    if _above0(x) and _contains0(y):
        key = "critic"
    elif _contains0(x) and _above0(y):
        key = "actor"
    elif _above0(x) and _above0(y):
        key = "both"
    else:
        key = "inconclusive"
    return dict(key=key, reading=E1_READINGS[key], b_minus_e1_ci=list(x), e1_minus_a_ci=list(y),
                b_minus_e1_above_0=_above0(x), b_minus_e1_contains_0=_contains0(x),
                e1_minus_a_above_0=_above0(y), e1_minus_a_contains_0=_contains0(y))


# ----------------------------------------------------------------------------- curve change
def curve_windows(cfg: IPPOConfig) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """(early, late) validation steps of the curve change: late = the last 3 validation points (L - 1.0M,
    L - 0.5M, L with the E2 schedule), early = the 6 points of the 1.5-2.0M window (late_eval_from and the 5 points
    before it at eval_interval)."""
    if not cfg.late_eval_interval or not cfg.eval_interval:
        raise ValueError("curve change needs the long-training validation schedule (late_eval_interval > 0)")
    early = tuple(cfg.late_eval_from - k * cfg.eval_interval for k in range(5, -1, -1))
    late = tuple(cfg.total_steps - k * cfg.late_eval_interval for k in (2, 1, 0))
    if early[0] < 0:
        raise ValueError(f"early window starts below 0: {early}")
    return early, late


def curve_change(eval_csv: str, cfg: IPPOConfig, column: str = "sample/deliveries_mean") -> Dict:
    """mean of `column` over the late window minus the mean over the early window, for one run."""
    with open(eval_csv) as f:
        rows = {int(float(r["steps"])): float(r[column]) for r in csv.DictReader(f)}
    early, late = curve_windows(cfg)
    missing = [s for s in early + late if s not in rows]
    if missing:
        raise CheckFailed(f"{eval_csv}: validation points missing: {missing}")
    e = float(np.mean([rows[s] for s in early]))
    la = float(np.mean([rows[s] for s in late]))
    return dict(early_steps=list(early), late_steps=list(late), early=e, late=la, change=la - e)


# ----------------------------------------------------------------------------- descriptive tables
def run_mean(records: List[Dict]) -> float:
    return float(np.mean([r["deliveries"] for r in records]))


def mean_sd(xs: Sequence[float]) -> Dict:
    xs = [float(x) for x in xs]
    return dict(mean=float(np.mean(xs)), sd=float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0, n=len(xs))


def points_table(evals: List[Dict], mode: str = "sample") -> Dict[str, Dict[int, Dict]]:
    """{'<learner>-<condition>': {point: mean ± SD across runs of the run means}} (descriptive)."""
    cells: Dict[str, Dict[int, List[float]]] = {}
    for e in evals:
        if mode in e["modes"]:
            cells.setdefault(f"{e['learner']}-{e['condition']}", {}).setdefault(e["steps"], []).append(
                run_mean(e["modes"][mode]))
    return {k: {p: mean_sd(v) for p, v in sorted(per.items())} for k, per in sorted(cells.items())}
