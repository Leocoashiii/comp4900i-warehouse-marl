"""Test evaluation and comparisons (Report §4.3-4.4): final models and references on the test seeds 20000-20099,
B vs A over runs (Welch, paired by run seed), B vs B with messages masked (paired per episode), per-receiver
masking (ReceiverMutedEnv), and the MAPPO comparison helpers (Report §4.5). No scipy: t quantiles are computed here."""

import math
import os
from dataclasses import replace
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from src.agents.heuristic import run_heuristic_episode
from src.agents.ippo import TEST_SEEDS, evaluate, load_policy, make_env
from src.agents.runner import run_episode
from src.agents.scripted import ScriptedPolicy
from src.envs.core import CoreConfig
from src.envs.observations import MessageEnv

REFERENCES = ("heuristic", "scripted-A", "scripted-B")
# per-episode scalars summarised as mean ± SD (None values skipped); wrapper-only keys are absent for the heuristic
SCALAR_KEYS = ("deliveries", "deliveries_per_1000", "waiting_per_delivery", "waiting_total", "return_delay_mean",
               "unreturned_at_T", "return_conflicts", "clashes", "stucks", "L_deliver_mean", "L_full_mean",
               "claim_releases", "wasted_travel", "forced_exits")


# ----------------------------------------------------------------------------- t distribution
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    tiny, eps = 1e-300, 1e-15
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise RuntimeError("incomplete beta did not converge")


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(ln_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(ln_front) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t >= 0 else tail


def t_quantile(p: float, df: float) -> float:
    """Inverse of t_cdf by bisection (p in (0, 1))."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    if p < 0.5:
        return -t_quantile(1.0 - p, df)
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ----------------------------------------------------------------------------- tests
def one_sample_t(d: Sequence[float], alpha: float = 0.05) -> Dict:
    """Mean of d with a two-sided t-test of mean 0 and its (1 - alpha) CI (paired tests use differences)."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 2:
        raise ValueError("need at least 2 values")
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1
    q = t_quantile(1 - alpha / 2, df)
    t = mean / se if se > 0 else (0.0 if mean == 0 else math.copysign(math.inf, mean))
    p = 2 * (1 - t_cdf(abs(t), df)) if math.isfinite(t) else 0.0
    return dict(n=n, mean=mean, sd=sd, se=se, df=df, t=t, p=p, ci=(mean - q * se, mean + q * se))


def welch(x: Sequence[float], y: Sequence[float], alpha: float = 0.05) -> Dict:
    """Two-sided Welch t-test of mean(y) - mean(x), with its (1 - alpha) CI."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = math.sqrt(vx + vy)
    diff = float(y.mean() - x.mean())
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1)) if se > 0 else float(len(x) + len(y) - 2)
    q = t_quantile(1 - alpha / 2, df)
    t = diff / se if se > 0 else 0.0
    p = 2 * (1 - t_cdf(abs(t), df))
    return dict(diff=diff, se=se, df=df, t=t, p=p, ci=(diff - q * se, diff + q * se))


# ----------------------------------------------------------------------------- evaluation
def evaluate_run(run_dir: str, seeds: Sequence[int] = TEST_SEEDS) -> Dict:
    """the run's final model on the test seeds; returns per-mode episode records."""
    path = os.path.join(run_dir, "final.pt")
    policy, cfg = load_policy(path)
    steps = torch.load(path, weights_only=False)["steps"]
    if steps != cfg.total_steps:
        raise ValueError(f"{path}: saved at step {steps}, run budget {cfg.total_steps}")
    env = make_env(cfg)
    modes = {"sample": evaluate(env, policy, seeds, greedy=False),
             "greedy": evaluate(env, policy, seeds, greedy=True)}
    if cfg.messages:  # same model, every message slot missing
        modes["sample_nomsg"] = evaluate(make_env(replace(cfg, messages=False)), policy, seeds, greedy=False)
    return dict(run=os.path.basename(os.path.normpath(run_dir)), condition=cfg.condition, run_seed=cfg.run_seed,
                steps=steps, modes=modes)


def evaluate_reference(name: str, seeds: Sequence[int] = TEST_SEEDS, n_requests: int = 2, horizon: int = 500,
                       wait_steps: int = 8) -> List[Dict]:
    """heuristic / scripted-A / scripted-B on the given seeds (same settings as the pilot)."""
    config = CoreConfig(n_requests=n_requests, horizon=horizon)
    out = []
    for s in seeds:
        if name == "heuristic":
            res = run_heuristic_episode(int(s), config)
        elif name in ("scripted-A", "scripted-B"):
            messages = name == "scripted-B"
            env = MessageEnv(messages=messages, config=config, wait_steps=wait_steps)
            res = run_episode(env, ScriptedPolicy.from_env(env, messages).act, int(s))
        else:
            raise ValueError(f"unknown reference {name!r}")
        res["seed"] = int(s)
        out.append(res)
    return out


# ----------------------------------------------------------------------------- summaries
def _ms(xs) -> Dict:
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return dict(mean=None, sd=None, n=0)
    return dict(mean=float(np.mean(xs)), sd=float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0, n=len(xs))


def episode_summary(records: List[Dict]) -> Dict:
    """Mean ± SD over episodes of every scalar metric; duplicate fraction pooled (sum num / sum den)."""
    out = {k: _ms([r.get(k) for r in records]) for k in SCALAR_KEYS if any(k in r for r in records)}
    if records and "duplicate_choices" in records[0]:
        num = sum(r["duplicate_choices"] for r in records)
        den = sum(r["request_choices"] for r in records)
        out["duplicate_fraction"] = dict(mean=num / den if den else None, sd=None, n=den)
    out["episodes"] = len(records)
    return out


def across_runs(run_summaries: List[Dict]) -> Dict:
    """Mean ± SD across runs of each run-level mean (one value per run seed)."""
    keys = [k for k in run_summaries[0] if k != "episodes"]
    return {k: _ms([s[k]["mean"] for s in run_summaries]) for k in keys} | {"runs": len(run_summaries)}


def run_means(evals: List[Dict], condition: str, mode: str = "sample") -> Dict[int, float]:
    """{run_seed: mean deliveries over the test episodes} for one condition and column."""
    out = {}
    for e in evals:
        if e["condition"] == condition:
            if e["run_seed"] in out:
                raise ValueError(f"run seed {e['run_seed']} of condition {condition} twice")
            out[e["run_seed"]] = float(np.mean([r["deliveries"] for r in e["modes"][mode]]))
    return out


def compare_run_means(x: Dict[int, float], y: Dict[int, float]) -> Dict:
    """Comparison over runs, y - x: Welch (primary) and paired by run seed (secondary)."""
    out = {}
    if len(x) >= 2 and len(y) >= 2:
        out["welch"] = welch(list(x.values()), list(y.values()))
    common = sorted(set(x) & set(y))
    if len(common) >= 2:
        out["paired_by_seed"] = one_sample_t([y[s] - x[s] for s in common]) | {"seeds": common}
    return out


def compare_b_vs_a(evals: List[Dict]) -> Dict:
    """Welch over runs (primary) and paired by run seed (secondary), `sample` column."""
    a, b = run_means(evals, "A"), run_means(evals, "B")
    return dict(A=a, B=b) | compare_run_means(a, b)


def compare_paired(evals: List[Dict], mode: str, base: str = "sample") -> Dict:
    """Paired masking comparison: per B run, d_e = deliveries(base) - deliveries(mode) on the same episode; per-seed paired t,
    combined t over the per-seed means (df = n_runs - 1)."""
    per_seed = {}
    for e in evals:
        if e["condition"] != "B":
            continue
        if e["run_seed"] in per_seed:
            raise ValueError(f"run seed {e['run_seed']} of condition B twice")
        with_msg = {r["seed"]: r["deliveries"] for r in e["modes"][base]}
        other = {r["seed"]: r["deliveries"] for r in e["modes"][mode]}
        if set(with_msg) != set(other):
            raise ValueError(f"{e['run']}: {base} and {mode} episodes differ")
        per_seed[e["run_seed"]] = one_sample_t([with_msg[s] - other[s] for s in sorted(with_msg)])
    out = dict(per_seed=per_seed)
    if len(per_seed) >= 2:
        out["combined"] = one_sample_t([v["mean"] for v in per_seed.values()])
    return out


def compare_messages(evals: List[Dict]) -> Dict:
    """per B run, d_e = deliveries(sample) - deliveries(sample_nomsg) on the same episode."""
    return compare_paired(evals, "sample_nomsg")


# ----------------------------------------------------------------------------- per-receiver masking
MUTE_MODES = ("sample_mute_picker", "sample_mute_carriers")


class ReceiverMutedEnv(MessageEnv):
    """Condition-B env in which the agents in `muted` receive only missing slots (missing = 1, zero payload).
    Every agent still sends; the other receivers, the masks and the env dynamics are exactly as in MessageEnv."""

    def __init__(self, muted: Sequence[int], config: CoreConfig = CoreConfig(), wait_steps: int = 8):
        super().__init__(messages=True, config=config, wait_steps=wait_steps)
        muted = frozenset(int(i) for i in muted)
        if not muted or not muted <= set(range(self.n_agents)):
            raise ValueError(f"muted receivers must be a non-empty subset of 0..{self.n_agents - 1}, got {sorted(muted)}")
        self.muted = muted

    def received(self, i: int) -> np.ndarray:
        if i in self.muted:
            return np.stack([self._missing] * (self.n_agents - 1))
        return super().received(i)


def muted_receivers(env: MessageEnv) -> Dict[str, Tuple[int, ...]]:
    """{mode: muted agent indices}; carriers are 0..n_carriers-1, the picker(s) after them."""
    carriers = tuple(range(env.n_carriers))
    pickers = tuple(range(env.n_carriers, env.n_agents))
    return {"sample_mute_picker": pickers, "sample_mute_carriers": carriers}


def evaluate_muted(run_dir: str, seeds: Sequence[int] = TEST_SEEDS) -> Dict:
    """a B run's final model on the test seeds, `sample` plus the two per-receiver muted columns."""
    path = os.path.join(run_dir, "final.pt")
    policy, cfg = load_policy(path)
    steps = torch.load(path, weights_only=False)["steps"]
    if steps != cfg.total_steps:
        raise ValueError(f"{path}: saved at step {steps}, run budget {cfg.total_steps}")
    if not cfg.messages:
        raise ValueError(f"{path}: per-receiver masking applies to condition B runs only")
    env = make_env(cfg)
    modes = {"sample": evaluate(env, policy, seeds, greedy=False)}
    for mode, muted in muted_receivers(env).items():
        menv = ReceiverMutedEnv(muted, config=cfg.core_config(), wait_steps=cfg.wait_steps)
        modes[mode] = evaluate(menv, policy, seeds, greedy=False)
    return dict(run=os.path.basename(os.path.normpath(run_dir)), condition=cfg.condition, run_seed=cfg.run_seed,
                steps=steps, modes=modes)


def contrast(picker: Dict, carriers: Dict) -> Dict:
    """c_s = mean d(mute picker) - mean d(mute carriers) per run seed; t-interval over the c_s."""
    if set(picker["per_seed"]) != set(carriers["per_seed"]):
        raise ValueError("the two comparisons cover different run seeds")
    seeds = sorted(picker["per_seed"])
    c = {s: picker["per_seed"][s]["mean"] - carriers["per_seed"][s]["mean"] for s in seeds}
    out = dict(per_seed=c)
    if len(c) >= 2:
        out["combined"] = one_sample_t([c[s] for s in seeds])
    return out


def receiver_reading(picker: Dict, con: Dict) -> str:
    """Reading of the per-receiver contrast: supports / contradicts / inconclusive."""
    lo_p = picker["combined"]["ci"][0]
    hi_p = picker["combined"]["ci"][1]
    lo_c, hi_c = con["combined"]["ci"]
    if (lo_p > 0 or hi_p < 0) and lo_c > 0:
        return "supports"
    if hi_c < 0:
        return "contradicts"
    return "inconclusive"


# ----------------------------------------------------------------------------- MAPPO comparisons
NEAREST_THRESHOLD = 0.40  # MAPPO-A's mean deliver-nearest fraction (about twice chance)
MAPPO_READINGS = {
    (True, True): "supports",
    (True, False): "partial: better, but not through the distance rules",
    (False, True): "partial: distance rule learned, no throughput gain",
    (False, False): "does not support",
}


def criterion_d(ippo_a: Dict[int, float], mappo_a: Dict[int, float], threshold: float = NEAREST_THRESHOLD) -> Dict:
    """Distance criterion on the per-run deliver-nearest fractions: the Welch 95% CI of MAPPO-A - IPPO-A is
    above 0 and MAPPO-A's mean is >= threshold (both values rounded to 6 decimals before the comparison)."""
    w = welch(list(ippo_a.values()), list(mappo_a.values()))
    mean = float(np.mean(list(mappo_a.values())))
    ci_above = round(w["ci"][0], 6) > 0
    level = round(mean, 6) >= threshold
    return dict(welch=w, mappo_mean=mean, ippo_mean=float(np.mean(list(ippo_a.values()))), threshold=threshold,
                ci_above_0=ci_above, mean_at_least_threshold=level, met=ci_above and level)


def mappo_reading(deliveries_welch: Dict, d_met: bool) -> Dict:
    """Reading rule of MAPPO-A vs IPPO-A. `deliveries_welch` is the Welch result of MAPPO-A - IPPO-A."""
    lo, hi = deliveries_welch["ci"]
    above = lo > 0
    reading = MAPPO_READINGS[(above, bool(d_met))]
    notes = []
    if not above and not d_met:
        notes.append("a negative result does not refute the hypothesis: the centralized critic removes only the "
                     "partial-observability part of the advantage noise, not the variance from the teammates' "
                     "stochastic policies")
    if hi < 0:
        notes.append("MAPPO-A delivers fewer than IPPO-A (deliveries CI below 0)")
    return dict(deliveries_ci_above_0=above, d_met=bool(d_met), reading=reading, notes=notes)


def cross_learner_delta(ippo_a: Sequence[float], ippo_b: Sequence[float], mappo_a: Sequence[float],
                        mappo_b: Sequence[float], alpha: float = 0.05) -> Dict:
    """Descriptive: delta = (MAPPO-B - MAPPO-A) - (IPPO-B - IPPO-A) over run means; SE = sqrt(sum s_g^2/n_g)
    over the 4 groups, Welch-Satterthwaite df, (1 - alpha) t-interval."""
    groups = [np.asarray(g, float) for g in (ippo_a, ippo_b, mappo_a, mappo_b)]
    if any(len(g) < 2 for g in groups):
        raise ValueError("need at least 2 runs per group")
    m = [float(g.mean()) for g in groups]
    v = [float(g.var(ddof=1)) / len(g) for g in groups]
    delta = (m[3] - m[2]) - (m[1] - m[0])
    se = math.sqrt(sum(v))
    df = sum(v) ** 2 / sum(vi ** 2 / (len(g) - 1) for vi, g in zip(v, groups)) if se > 0 else float(
        sum(len(g) for g in groups) - 4)
    q = t_quantile(1 - alpha / 2, df)
    return dict(delta=delta, se=se, df=df, ci=(delta - q * se, delta + q * se),
                means=dict(zip(("IPPO-A", "IPPO-B", "MAPPO-A", "MAPPO-B"), m)), n=[len(g) for g in groups])
