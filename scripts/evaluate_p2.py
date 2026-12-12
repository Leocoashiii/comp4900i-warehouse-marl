"""Per-receiver message masking on the test seeds (Report §4.4): for every condition-B run, recompute `sample` and check
it against the stored test records (--test), then evaluate with only the picker or only the carriers muted and
compare each with `sample` (paired per episode), plus the picker-minus-carriers contrast."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents.ippo import TEST_SEEDS, _jsonable, load_policy  # noqa: E402
from src.agents.test_eval import (MUTE_MODES, across_runs, compare_paired, contrast, receiver_reading,  # noqa: E402
                                  episode_summary, evaluate_muted)

ROW_KEYS = ("deliveries", "duplicate_fraction", "claim_releases", "wasted_travel", "waiting_per_delivery",
            "return_delay_mean", "unreturned_at_T", "return_conflicts", "clashes", "L_full_mean")


def _git(*args) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def read_jsonl(path: str):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(_jsonable(r)) + "\n")


def b_run_dirs(root: str):
    out = []
    for p in sorted(Path(root).glob("*/final.pt")):
        _, cfg = load_policy(str(p))
        if cfg.messages:
            out.append(str(p.parent))
    return out


def stored_modes(test_dir: str, run: str, seeds) -> dict:
    """The stored test records of `sample` and `sample_nomsg` for this run, restricted to `seeds`, in seed order."""
    path = os.path.join(test_dir, "runs", f"{run}.jsonl")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no stored test records for {run}: {path}")
    want = set(seeds)
    out = {}
    for mode in ("sample", "sample_nomsg"):
        recs = {r["seed"]: r for r in read_jsonl(path) if r["mode"] == mode and r["seed"] in want}
        if set(recs) != want:
            raise ValueError(f"{path}: stored {mode} records do not cover the requested seeds")
        out[mode] = [recs[s] for s in seeds]
    return out


CHECK_KEYS = ("seed", "deliveries", "decisions", "clashes", "L_full", "waiting_total")


def _norm(v):
    # same form as the stored JSON (tuples -> lists, numpy -> python); _jsonable takes a dict
    return json.loads(json.dumps(_jsonable({"v": v})))["v"]


def check_determinism(e: dict, stored: dict) -> None:
    """the recomputed `sample` must equal the stored `sample`, episode by episode."""
    new, old = e["modes"]["sample"], stored["sample"]
    if len(new) != len(old):
        raise SystemExit(f"{e['run']}: {len(new)} recomputed episodes vs {len(old)} stored. Stopping.")
    bad = [(a["seed"], a["deliveries"], b["deliveries"]) for a, b in zip(new, old)
           if any(_norm(a[k]) != b[k] for k in CHECK_KEYS)]
    if bad:
        raise SystemExit(f"{e['run']}: recomputed `sample` differs from the stored test records "
                         f"(seed, new, stored): {bad[:5]}{' ...' if len(bad) > 5 else ''}. Stopping.")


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
    lines = ["# Per-receiver message masking (test seeds "
             f"{summary['test_seeds'][0]}–{summary['test_seeds'][1]})", "",
             "IPPO-B rows: mean ± SD across run seeds of each run's mean over the test episodes. `sample_nomsg` is "
             "read from the stored test records (descriptive only here).", "",
             "| column | " + " | ".join(ROW_KEYS) + " |", "|---" * (len(ROW_KEYS) + 1) + "|"]
    for name, row in summary["table"].items():
        lines.append(f"| {name} | " + " | ".join(fmt(row.get(k)) for k in ROW_KEYS) + " |")
    for mode in MUTE_MODES:
        c = summary["comparisons"][mode]
        lines += ["", f"## sample − {mode} (paired per episode)", "",
                  "| run seed | mean d | 95% CI | p |", "|---|---|---|---|"]
        for s, v in sorted(c["per_seed"].items()):
            lines.append(f"| {s} | {v['mean']:+.3f} | {ci(v['ci'])} | {v['p']:.3f} |")
        if "combined" in c:
            k = c["combined"]
            lines += ["", f"- **Combined (t over the {k['n']} per-seed means, df = {k['df']}):** {k['mean']:+.3f}, "
                          f"95% CI {ci(k['ci'])}, p = {k['p']:.3f}"]
    con = summary["contrast"]
    lines += ["", "## Contrast d(mute picker) − d(mute carriers) (descriptive)", "",
              "Per run seed: " + ", ".join(f"{s}: {v:+.3f}" for s, v in sorted(con["per_seed"].items()))]
    if "combined" in con:
        k = con["combined"]
        lines += [f"- **Combined (df = {k['df']}):** {k['mean']:+.3f}, 95% CI {ci(k['ci'])}, p = {k['p']:.3f}",
                  f"- **Reading:** {summary['reading']}"]
    lines += ["", "Caveat: muted slots are inputs B never saw in training after o_0, so each drop may "
                  "overstate the reliance on messages; the two partial drops need not add up to the full-mask drop."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/main")
    ap.add_argument("--test", default="results/test", help="evaluate_test.py output folder with the stored records")
    ap.add_argument("--out", default="results/p2")
    ap.add_argument("--n-seeds", type=int, default=len(TEST_SEEDS),
                    help="use only the first n test seeds (smoke tests; the report uses all 100)")
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f"{args.out} already exists; choose another --out or move it away")
    seeds = TEST_SEEDS[:args.n_seeds]
    dirs = b_run_dirs(args.runs)
    if not dirs:
        sys.exit(f"no condition-B run folder with final.pt under {args.runs}")
    os.makedirs(args.out)
    with open(os.path.join(args.out, "commit.txt"), "w") as f:
        f.write(f"{_git('rev-parse', 'HEAD')}\ngit status --porcelain:\n{_git('status', '--porcelain') or '(clean)'}\n"
                f"runs: {args.runs}\nstored test records: {args.test}\n"
                f"test seeds: {seeds[0]}-{seeds[-1]} ({len(seeds)})\n")

    evals = []
    for d in dirs:
        e = evaluate_muted(d, seeds)
        stored = stored_modes(args.test, e["run"], seeds)
        check_determinism(e, stored)
        write_jsonl(os.path.join(args.out, "runs", f"{e['run']}.jsonl"),
                    ({"mode": m, **r} for m, recs in e["modes"].items() for r in recs))
        e["modes"]["sample_nomsg"] = stored["sample_nomsg"]  # descriptive row only
        evals.append(e)
        print(f"{e['run']}: sample matches the stored records; " + ", ".join(
            f"{m} {episode_summary(r)['deliveries']['mean']:.2f}" for m, r in e["modes"].items()), flush=True)

    table = {}
    for m in ("sample",) + MUTE_MODES + ("sample_nomsg",):
        table[f"IPPO-B {m}"] = across_runs([episode_summary(e["modes"][m]) for e in evals])
    comps = {m: compare_paired(evals, m) for m in MUTE_MODES}
    con = contrast(comps["sample_mute_picker"], comps["sample_mute_carriers"])
    summary = dict(test_seeds=[seeds[0], seeds[-1], len(seeds)], runs=[e["run"] for e in evals], table=table,
                   comparisons=comps, contrast=con)
    if "combined" in con:
        summary["reading"] = receiver_reading(comps["sample_mute_picker"], con)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    md = markdown(summary)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
