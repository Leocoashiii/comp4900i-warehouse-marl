"""Headroom pilot (Report §4.1): heuristic, scripted-A and scripted-B in the settings S0, S1 and S2 on the pilot seeds
30000-30019 (no training), with the headroom table and selection rule of src/agents/headroom.py. Writes
results/headroom/commit.txt, <S>/<policy>_R<r>.jsonl, summary.json and summary.md; needs a clean working tree."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.pilot import PILOT_SEEDS, POLICIES, T, W, aggregate, fmt, markdown, run_one  # noqa: E402
from src.agents.headroom import (HEURISTIC_MIN, REL_THRESHOLD, SETTINGS, headroom, qualifies,  # noqa: E402
                                 select)


def git_state() -> str:
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
    return head, status


def headroom_markdown(rows, outcome) -> str:
    lines = ["| setting | agents (c + p) | R | heuristic | scripted-A | scripted-B | H = B − A (95% CI) | H / A "
             "| heuristic − A | wait frac carriers A / B | wait frac pickers A / B | qualifies |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lo, hi = r["H_ci"]
        lines.append(
            f"| {r['setting']} | {r['n_carriers']} + {r['n_pickers']} | {r['R']} | {r['heuristic']:.2f} | "
            f"{r['scripted_a']:.2f} | {r['scripted_b']:.2f} | {r['H']:+.2f} [{lo:+.2f}, {hi:+.2f}] | "
            f"{r['relative']:.3f} | {r['heuristic_minus_a']:+.2f} | "
            f"{fmt(r['wf_carriers'][0], 2)} / {fmt(r['wf_carriers'][1], 2)} | "
            f"{fmt(r['wf_pickers'][0], 2)} / {fmt(r['wf_pickers'][1], 2)} | "
            f"{'control' if r['setting'] == 'S0' else ('yes' if r['qualifies'] else 'no')} |")
    decision = (f"switch to {outcome['choice']}" if outcome["switch"] else
                "S1 does not qualify -> stop and discuss (no automatic S2, no automatic no-switch)")
    lines.append("")
    lines.append(f"Selection rule: H / A >= {REL_THRESHOLD} and heuristic >= {HEURISTIC_MIN}. "
                 f"Qualifying: {outcome['qualifying'] or 'none'}. "
                 f"Outcome: {decision}.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=len(PILOT_SEEDS))
    ap.add_argument("--out", default="results/headroom")
    ap.add_argument("--allow-dirty", action="store_true", help="run from a dirty tree (dry runs only)")
    args = ap.parse_args()
    head, status = git_state()
    if status and not args.allow_dirty:
        sys.exit("working tree is not clean; commit first or pass --allow-dirty for a dry run")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "commit.txt").write_text(f"{head}\n{status or '(clean)'}\n")
    seeds = PILOT_SEEDS[:args.episodes]

    summary, rows, t0 = {}, [], time.perf_counter()
    for name, (n_c, n_p, Rs) in SETTINGS.items():
        (out / name).mkdir(exist_ok=True)
        for R in Rs:
            per_policy, deliveries = {}, {}
            for policy in POLICIES:
                eps = []
                with open(out / name / f"{policy}_R{R}.jsonl", "w") as f:
                    for seed in seeds:
                        rec = run_one(policy, R, seed, n_carriers=n_c, n_pickers=n_p)
                        rec.update(setting=name, n_carriers=n_c, n_pickers=n_p, policy=policy, R=R, seed=seed,
                                   T=T, W=W)
                        f.write(json.dumps(rec) + "\n")
                        eps.append(rec)
                per_policy[policy] = aggregate(eps)
                deliveries[policy] = {e["seed"]: e["deliveries"] for e in eps}
                summary[f"{name} {policy} R={R}"] = per_policy[policy]
                d = per_policy[policy]["deliveries"]
                print(f"{name} {policy:11s} R={R}: deliveries {d[0]:.2f} ± {d[1]:.2f}  "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)
            row = headroom(seeds, deliveries["heuristic"], deliveries["scripted-A"], deliveries["scripted-B"])
            row.update(setting=name, R=R, n_carriers=n_c, n_pickers=n_p, n_agents=n_c + n_p,
                       wf_carriers=(per_policy["scripted-A"]["waiting_fraction_carriers"][0],
                                    per_policy["scripted-B"]["waiting_fraction_carriers"][0]),
                       wf_pickers=(per_policy["scripted-A"]["waiting_fraction_pickers"][0],
                                   per_policy["scripted-B"]["waiting_fraction_pickers"][0]),
                       wf_heuristic=(per_policy["heuristic"]["waiting_fraction_carriers"][0],
                                     per_policy["heuristic"]["waiting_fraction_pickers"][0]))
            row["qualifies"] = qualifies(row)
            rows.append(row)
    outcome = select(rows)
    (out / "summary.json").write_text(json.dumps(dict(configs=summary, headroom=rows, outcome=outcome,
                                                      commit=head, seeds=seeds), indent=1))
    md = ["## Headroom", "", headroom_markdown(rows, outcome), "", "## All metrics", "",
          markdown(summary, cols=list(summary))]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
