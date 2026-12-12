"""Pilot before training (Report §4.1): heuristic, scripted-A and scripted-B, 20 episodes each at R = 2 and R = 3 on the
pilot seeds 30000-30019 (T = 500, W = 8). Writes results/pilot/<policy>_R<r>.jsonl, summary.json and summary.md."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents.heuristic import run_heuristic_episode  # noqa: E402
from src.agents.runner import run_episode  # noqa: E402
from src.agents.scripted import ScriptedPolicy  # noqa: E402
from src.envs.core import CoreConfig  # noqa: E402
from src.envs.observations import MessageEnv  # noqa: E402

PILOT_SEEDS = list(range(30000, 30020))
# Seed ranges: validation, test, training (100000 + run_seed * 10000 + episode index)
assert not set(PILOT_SEEDS) & (set(range(10000, 10020)) | set(range(20000, 20100)))
assert max(PILOT_SEEDS) < 100000
T, W = 500, 8
POLICIES = ("heuristic", "scripted-A", "scripted-B")


def run_one(policy: str, R: int, seed: int, n_carriers: int = 2, n_pickers: int = 1) -> dict:
    """One pilot episode. The defaults are the main setting S0 (the headroom pilot sets n_carriers / n_pickers)."""
    config = CoreConfig(n_carriers=n_carriers, n_pickers=n_pickers, n_requests=R, horizon=T)
    if policy == "heuristic":
        return run_heuristic_episode(seed, config)
    messages = policy == "scripted-B"
    env = MessageEnv(messages=messages, config=config, wait_steps=W)
    return run_episode(env, ScriptedPolicy.from_env(env, messages).act, seed)


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0


def aggregate(eps: list) -> dict:
    pool = lambda key: [x for e in eps for x in e[key]]  # noqa: E731
    l_del, l_full, delay = pool("L_deliver"), pool("L_full"), pool("return_delay")
    out = dict(episodes=len(eps))
    for key in ("deliveries", "deliveries_per_1000", "waiting_total", "waiting_carriers", "waiting_picker",
                "waiting_per_delivery", "return_conflicts", "clashes", "stucks", "unreturned_at_T",
                "steps_per_sec", "waiting_fraction_carriers", "waiting_fraction_pickers"):
        out[key] = ms([e[key] for e in eps])
    out["L_deliver"] = dict(mean=float(np.mean(l_del)), median=float(np.median(l_del)),
                            p90=float(np.percentile(l_del, 90)), n=len(l_del))
    out["L_full"] = dict(mean=float(np.mean(l_full)), median=float(np.median(l_full)),
                         p90=float(np.percentile(l_full, 90)), n=len(l_full))
    out["return_delay"] = dict(mean=float(np.mean(delay)), median=float(np.median(delay)), n=len(delay))
    n_agents = len(eps[0]["assignments"])
    if "decisions" in eps[0]:
        out["decisions_per_agent"] = [ms([e["decisions"][i] for e in eps]) for i in range(n_agents)]
        num = sum(e["duplicate_choices"] for e in eps)
        den = sum(e["request_choices"] for e in eps)
        out["duplicate_fraction"] = num / den if den else None
        out["duplicates"] = (num, den)
        for key in ("wasted_travel", "claim_releases", "claims_abandoned", "forced_exits"):
            out[key] = ms([e[key] for e in eps])
        out["keep_waiting_per_agent"] = [ms([e["keep_waiting"][i] for e in eps]) for i in range(n_agents)]
    out["assignments_per_agent"] = [ms([e["assignments"][i] for e in eps]) for i in range(n_agents)]
    return out


def fmt(x, d=1):
    if x is None:
        return "–"
    if isinstance(x, tuple):
        m, s = x
        return "–" if m is None else f"{m:.{d}f} ± {s:.{d}f}"
    return f"{x:.{d}f}" if isinstance(x, float) else str(x)


def markdown(summary: dict, cols=None) -> str:
    cols = cols or [f"{p} R={r}" for r in (2, 3) for p in POLICIES]
    keys = [k for k in cols if k in summary]
    rows = [
        ("Deliveries / episode", lambda s: fmt(s["deliveries"])),
        ("Deliveries / 1000 steps", lambda s: fmt(s["deliveries_per_1000"])),
        ("L_deliver mean / median / p90", lambda s: "{:.1f} / {:.0f} / {:.0f}".format(
            s["L_deliver"]["mean"], s["L_deliver"]["median"], s["L_deliver"]["p90"])),
        ("L_full mean / median / p90", lambda s: "{:.1f} / {:.0f} / {:.0f}".format(
            s["L_full"]["mean"], s["L_full"]["median"], s["L_full"]["p90"])),
        ("Return delay mean", lambda s: fmt(s["return_delay"]["mean"])),
        ("Unreturned at T", lambda s: fmt(s["unreturned_at_T"])),
        ("Waiting total", lambda s: fmt(s["waiting_total"], 0)),
        ("  carriers / picker", lambda s: f"{fmt(s['waiting_carriers'][0], 0)} / {fmt(s['waiting_picker'][0], 0)}"),
        ("Waiting per delivery", lambda s: fmt(s["waiting_per_delivery"])),
        ("Waiting fraction carriers / pickers", lambda s: "{} / {}".format(
            fmt(s["waiting_fraction_carriers"], 2), fmt(s["waiting_fraction_pickers"], 2))),
        ("Decisions / agent / ep (carriers, pickers)", lambda s: ", ".join(
            fmt(x[0], 0) for x in s["decisions_per_agent"]) if "decisions_per_agent" in s else "–"),
        ("  of which keep-waiting", lambda s: ", ".join(
            fmt(x[0], 0) for x in s["keep_waiting_per_agent"]) if "keep_waiting_per_agent" in s else "–"),
        ("Env target assignments / agent / ep", lambda s: ", ".join(
            fmt(x[0], 0) for x in s["assignments_per_agent"])),
        ("Duplicate fraction", lambda s: "–" if s.get("duplicate_fraction") is None else
            "{:.2f} ({}/{})".format(s["duplicate_fraction"], *s["duplicates"])),
        ("Wasted travel / ep", lambda s: fmt(s.get("wasted_travel"))),
        ("Claim releases / ep", lambda s: fmt(s.get("claim_releases"))),
        ("Forced exits / ep", lambda s: fmt(s.get("forced_exits"))),
        ("Return conflicts / ep", lambda s: fmt(s["return_conflicts"])),
        ("Clashes / ep", lambda s: fmt(s["clashes"])),
        ("Stucks / ep", lambda s: fmt(s["stucks"])),
        ("Steps / s", lambda s: fmt(s["steps_per_sec"], 0)),
    ]
    lines = ["| Metric | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for name, f in rows:
        lines.append(f"| {name} | " + " | ".join(f(summary[k]) for k in keys) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=len(PILOT_SEEDS))
    ap.add_argument("--out", default="results/pilot")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = PILOT_SEEDS[:args.episodes]
    summary = {}
    t0 = time.perf_counter()
    for R in (2, 3):
        for policy in POLICIES:
            eps = []
            with open(out_dir / f"{policy}_R{R}.jsonl", "w") as f:
                for seed in seeds:
                    rec = run_one(policy, R, seed)
                    rec.update(policy=policy, R=R, seed=seed, T=T, W=W)
                    f.write(json.dumps(rec) + "\n")
                    eps.append(rec)
            summary[f"{policy} R={R}"] = aggregate(eps)
            d = summary[f"{policy} R={R}"]["deliveries"]
            print(f"{policy:11s} R={R}: deliveries {d[0]:.2f} ± {d[1]:.2f}  ({time.perf_counter() - t0:.0f}s)")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    md = markdown(summary)
    (out_dir / "summary.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
