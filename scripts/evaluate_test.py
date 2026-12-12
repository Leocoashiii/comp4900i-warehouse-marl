"""Test evaluation of the main runs and the references (Report §4.3-4.4): every run under --runs with a final.pt and
the heuristic, scripted-A and scripted-B on the test seeds 20000-20099, then B vs A and B vs B with messages masked.
Writes commit.txt, runs/*.jsonl, references/*.jsonl, summary.json and summary.md to --out (never overwrites)."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents.ippo import TEST_SEEDS, _jsonable  # noqa: E402
from src.agents.test_eval import (REFERENCES, across_runs, compare_b_vs_a, compare_messages,  # noqa: E402
                                  episode_summary, evaluate_reference, evaluate_run)

ROW_KEYS = ("deliveries", "duplicate_fraction", "claim_releases", "wasted_travel", "waiting_per_delivery",
            "return_delay_mean", "unreturned_at_T", "return_conflicts", "clashes", "L_full_mean")


def _git(*args) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def write_jsonl(path: str, rows) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(_jsonable(r)) + "\n")


def run_dirs(root: str):
    return sorted(str(p.parent) for p in Path(root).glob("*/final.pt"))


def fmt(cell) -> str:
    if cell is None or cell.get("mean") is None:
        return "–"
    s = f"{cell['mean']:.2f}"
    if cell.get("sd") is not None:
        s += f" ± {cell['sd']:.2f}"
    return s


def ci(c) -> str:
    return f"[{c[0]:+.2f}, {c[1]:+.2f}]"


def markdown(summary: dict) -> str:
    lines = ["# Test results (seeds 20000–20099)", "",
             "References: mean ± SD over test episodes. IPPO rows: mean ± SD **across run seeds** of each run's "
             "mean over the test episodes (duplicate fraction: pooled per run).", "",
             "| policy | " + " | ".join(ROW_KEYS) + " |", "|---" * (len(ROW_KEYS) + 1) + "|"]
    for name, row in summary["table"].items():
        lines.append(f"| {name} | " + " | ".join(fmt(row.get(k)) for k in ROW_KEYS) + " |")
    c1 = summary["comparison_1_B_vs_A"]
    lines += ["", "## Comparison 1: B vs A (`sample` column)", "",
              "Per run seed (mean deliveries over the test episodes): A " +
              ", ".join(f"{s}: {v:.2f}" for s, v in sorted(c1["A"].items())) + "; B " +
              ", ".join(f"{s}: {v:.2f}" for s, v in sorted(c1["B"].items())), ""]
    if "welch" in c1:
        w = c1["welch"]
        lines.append(f"- **Welch (primary):** B − A = {w['diff']:+.3f}, 95% CI {ci(w['ci'])}, t = {w['t']:.2f}, "
                     f"df = {w['df']:.1f}, p = {w['p']:.3f}")
    else:
        lines.append("- Welch: needs at least 2 runs per condition")
    if "paired_by_seed" in c1:
        p = c1["paired_by_seed"]
        lines.append(f"- Paired by run seed (secondary): mean difference {p['mean']:+.3f}, 95% CI {ci(p['ci'])}, "
                     f"t = {p['t']:.2f}, df = {p['df']}, p = {p['p']:.3f}")
    c2 = summary["comparison_2_B_vs_B_nomsg"]
    lines += ["", "## Comparison 2: B vs B with messages masked (paired per episode)", "",
              "| run seed | mean d = sample − sample_nomsg | 95% CI | p |", "|---|---|---|---|"]
    for s, v in sorted(c2["per_seed"].items()):
        lines.append(f"| {s} | {v['mean']:+.3f} | {ci(v['ci'])} | {v['p']:.3f} |")
    if "combined" in c2:
        c = c2["combined"]
        lines += ["", f"- **Combined (t over the {c['n']} per-seed means, df = {c['df']}):** {c['mean']:+.3f}, "
                      f"95% CI {ci(c['ci'])}, p = {c['p']:.3f}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/main")
    ap.add_argument("--out", default="results/test")
    ap.add_argument("--n-seeds", type=int, default=len(TEST_SEEDS),
                    help="use only the first n test seeds (smoke tests; the report uses all 100)")
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f"{args.out} already exists; choose another --out or move it away")
    seeds = TEST_SEEDS[:args.n_seeds]
    dirs = run_dirs(args.runs)
    if not dirs:
        sys.exit(f"no run folder with final.pt under {args.runs}")
    os.makedirs(args.out)
    with open(os.path.join(args.out, "commit.txt"), "w") as f:
        f.write(f"{_git('rev-parse', 'HEAD')}\ngit status --porcelain:\n{_git('status', '--porcelain') or '(clean)'}\n"
                f"runs: {args.runs}\ntest seeds: {seeds[0]}-{seeds[-1]} ({len(seeds)})\n")

    table = {}
    for name in REFERENCES:
        recs = evaluate_reference(name, seeds)
        write_jsonl(os.path.join(args.out, "references", f"{name}.jsonl"), recs)
        table[name] = episode_summary(recs)
        print(f"{name}: deliveries {table[name]['deliveries']['mean']:.2f}", flush=True)

    evals = []
    for d in dirs:
        e = evaluate_run(d, seeds)
        write_jsonl(os.path.join(args.out, "runs", f"{e['run']}.jsonl"),
                    ({"mode": m, **r} for m, recs in e["modes"].items() for r in recs))
        evals.append(e)
        print(f"{e['run']}: " + ", ".join(f"{m} {episode_summary(r)['deliveries']['mean']:.2f}"
                                          for m, r in e["modes"].items()), flush=True)

    per_run = {}
    for e in evals:
        for m, recs in e["modes"].items():
            per_run.setdefault((e["condition"], m), []).append(episode_summary(recs))
    for (cond, m), sums in sorted(per_run.items()):
        table[f"IPPO-{cond} {m}"] = across_runs(sums)

    summary = dict(test_seeds=[seeds[0], seeds[-1], len(seeds)], runs=[e["run"] for e in evals], table=table,
                   comparison_1_B_vs_A=compare_b_vs_a(evals), comparison_2_B_vs_B_nomsg=compare_messages(evals))
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    md = markdown(summary)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
