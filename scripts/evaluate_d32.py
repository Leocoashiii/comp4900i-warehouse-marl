"""Test evaluation of E1 (IPPO-B whose critic sees no messages, Report §4.5; --part e1) and of long training E2
(checkpoints at 2/5/10/20x10^6, Report §4.6; --part e2): test deliveries, B - A per point, masking, deliver-nearest
fractions, validation-curve change. Needs a clean working tree (or --allow-dirty); never overwrites --out."""

import argparse
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents.choice_stats import records_match  # noqa: E402
from src.agents.critic_ev import critic_ev  # noqa: E402
from src.agents.d32_eval import (E2_POINTS, CheckFailed, curve_change, e1_reading, evaluate_job,  # noqa: E402
                                 mean_sd, points_table, run_mean, same_policy)
from src.agents.ippo import TEST_SEEDS, VALIDATION_SEEDS, IPPOConfig, _jsonable, load_policy  # noqa: E402
from src.agents.test_eval import (across_runs, compare_b_vs_a, compare_messages, compare_run_means,  # noqa: E402
                                  episode_summary)

ROW_KEYS = ("deliveries", "duplicate_fraction", "claim_releases", "wasted_travel", "waiting_per_delivery",
            "return_delay_mean", "unreturned_at_T", "return_conflicts", "clashes", "L_full_mean")
ROLES = ("carrier", "picker")
STORED_NAME = re.compile(r"^([AB])_seed(\d+)_(\d+)\.jsonl$")
STATUS = "exploratory (D32); the main conclusion stays D27"


def _git(*args) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def write_jsonl(path: str, rows) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(_jsonable(r)) + "\n")


def load_jsonl(path: str):
    with open(path) as f:
        return [json.loads(line) for line in f]


def read_config(path: str) -> IPPOConfig:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return IPPOConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in ck["config"].items()})


def find_runs(root: str, critics):
    """{(learner, condition): {run_seed: (run_dir, cfg)}} for every final.pt under root; critic must be in critics."""
    out = {}
    for p in sorted(Path(root).rglob("final.pt")):
        if "checkpoints" in p.parts:
            continue
        cfg = read_config(str(p))
        if cfg.critic not in critics:
            raise CheckFailed(f"{p}: critic {cfg.critic!r}, expected one of {critics}")
        key = ("E1" if cfg.critic == "local_nomsg" else cfg.algo, cfg.condition)
        if cfg.run_seed in out.setdefault(key, {}):
            raise CheckFailed(f"{root}: run seed {cfg.run_seed} of {key} twice")
        out[key][cfg.run_seed] = (str(p.parent), cfg)
    if not out:
        raise CheckFailed(f"{root}: no runs found")
    return out


def stored_records(test_dir: str):
    """{(condition, run_seed, steps): {mode: [records without 'mode']}} from <test_dir>/runs/<C>_seed<s>_<steps>.jsonl."""
    out = {}
    for p in sorted(Path(test_dir, "runs").glob("*.jsonl")):
        m = STORED_NAME.match(p.name)
        if not m:
            continue
        modes = {}
        for r in load_jsonl(str(p)):
            modes.setdefault(r["mode"], []).append({k: v for k, v in r.items() if k != "mode"})
        out[(m.group(1), int(m.group(2)), int(m.group(3)))] = modes
    return out


def run_pool(jobs, workers: int):
    if workers <= 1:
        return [evaluate_job(j) for j in jobs]
    with mp.get_context("spawn").Pool(workers) as pool:
        return pool.map(evaluate_job, jobs, chunksize=1)


def save_eval(out: str, e: dict) -> None:
    name = f"{e['learner']}_{e['condition']}_seed{e['run_seed']}_{e['steps']}"
    write_jsonl(os.path.join(out, "runs", name + ".jsonl"),
                ({"mode": m, **r} for m, recs in e["modes"].items() for r in recs))
    write_jsonl(os.path.join(out, "choices", name + ".jsonl"), e["choices"])


def commit_info(args, extra: str) -> str:
    return (f"{_git('rev-parse', 'HEAD')}\ngit status --porcelain:\n{_git('status', '--porcelain') or '(clean)'}\n"
            f"{extra}")


# ----------------------------------------------------------------------------- E1
def evaluate_e1(args) -> dict:
    seeds, val_seeds = TEST_SEEDS[:args.n_seeds], VALIDATION_SEEDS[:args.n_val]
    runs = find_runs(args.e1, ("local_nomsg",))
    if set(runs) != {("E1", "B")}:
        raise CheckFailed(f"{args.e1}: expected only E1 condition-B runs, found {sorted(runs)}")
    e1 = runs[("E1", "B")]
    with open(os.path.join(args.out, "commit.txt"), "w") as f:
        f.write(commit_info(args, f"e1 runs: {args.e1}\nippo test records: {args.ippo_test}\n"
                                  f"test seeds: {seeds[0]}-{seeds[-1]} ({len(seeds)})\n"
                                  f"validation seeds: {val_seeds[0]}-{val_seeds[-1]} ({len(val_seeds)})\n"))
    jobs = [(os.path.join(d, "final.pt"), seeds, cfg.total_steps,
             dict(critic="local_nomsg", messages=True, run_seed=s)) for s, (d, cfg) in sorted(e1.items())]
    evals = run_pool(jobs, args.workers)
    for e in evals:
        save_eval(args.out, e)
        print(f"E1 seed {e['run_seed']}: " + ", ".join(f"{m} {run_mean(r):.2f}" for m, r in e["modes"].items()),
              flush=True)

    stored = stored_records(args.ippo_test)
    steps = {cfg.total_steps for _, cfg in e1.values()}
    if len(steps) != 1:
        raise CheckFailed(f"E1 runs have different budgets: {steps}")
    (budget,) = steps
    ippo = {c: {s: v["sample"][:len(seeds)] for (cc, s, st), v in stored.items() if cc == c and st == budget}
            for c in "AB"}
    for c in "AB":
        if len(ippo[c]) < 2 or any(len(r) != len(seeds) for r in ippo[c].values()):
            raise CheckFailed(f"{args.ippo_test}: need IPPO-{c} `sample` records at {budget} steps for >= 2 runs")
    ippo_means = {c: {s: run_mean(r) for s, r in ippo[c].items()} for c in "AB"}
    e1_means = {e["run_seed"]: run_mean(e["modes"]["sample"]) for e in evals}
    b_minus_e1 = compare_run_means(e1_means, ippo_means["B"])  # y - x = IPPO-B - E1
    e1_minus_a = compare_run_means(ippo_means["A"], e1_means)  # E1 - IPPO-A
    reading = e1_reading(b_minus_e1["welch"], e1_minus_a["welch"])

    ev = {}
    for s, (d, _) in sorted(e1.items()):
        policy, cfg = load_policy(os.path.join(d, "final.pt"))
        ev[s] = critic_ev(cfg, policy, val_seeds)
    ev_summary = {r: mean_sd([v[r]["ev"] for v in ev.values()]) for r in ROLES}
    print("EV E1: " + ", ".join(f"{r} {ev_summary[r]['mean']:.3f}" for r in ROLES), flush=True)
    ev_ref = {}
    if args.ev_ref and os.path.exists(args.ev_ref):
        ref = json.load(open(args.ev_ref))["explained_variance"]
        ev_ref = {k: ref[k]["summary"] for k in ("IPPO-A", "IPPO-B") if k in ref}

    table = {f"IPPO-{c} sample (D27)": across_runs([episode_summary(r) for r in ippo[c].values()]) for c in "AB"}
    for m in ("sample", "greedy", "sample_nomsg"):
        table[f"E1 {m}"] = across_runs([episode_summary(e["modes"][m]) for e in evals])
    return dict(part="e1", status=STATUS, test_seeds=[seeds[0], seeds[-1], len(seeds)],
                validation_seeds=[val_seeds[0], val_seeds[-1], len(val_seeds)], budget=budget, table=table,
                E1=e1_means, IPPO_A=ippo_means["A"], IPPO_B=ippo_means["B"],
                ippo_b_minus_e1=b_minus_e1, e1_minus_ippo_a=e1_minus_a, reading=reading,
                e1_vs_e1_nomsg=compare_messages([e | {"condition": "B"} for e in evals]),
                explained_variance=dict(per_run={s: {r: v[r]["ev"] for r in ROLES} for s, v in ev.items()},
                                        summary=ev_summary, reference_d31=ev_ref),
                choice_stats_not_in_d32={e["run_seed"]: e["choice_summary"] for e in evals})


# ----------------------------------------------------------------------------- E2
def evaluate_e2(args) -> dict:
    seeds = TEST_SEEDS[:args.n_seeds]
    points = tuple(args.points)
    runs = find_runs(args.e2, ("local", "state"))
    want = {(lr, c) for lr in ("IPPO", "MAPPO") for c in "AB"}
    if set(runs) != want:
        raise CheckFailed(f"{args.e2}: expected runs of {sorted(want)}, found {sorted(runs)}")
    seed_sets = {k: sorted(v) for k, v in runs.items()}
    if len({tuple(v) for v in seed_sets.values()}) != 1:
        raise CheckFailed(f"{args.e2}: run seeds differ between learners / conditions: {seed_sets}")
    with open(os.path.join(args.out, "commit.txt"), "w") as f:
        f.write(commit_info(args, f"e2 runs: {args.e2}\nippo test records: {args.ippo_test}\n"
                                  f"mappo test records: {args.mappo_test}\ntest points: {list(points)}\n"
                                  f"check point: {args.check_point}\n"
                                  f"test seeds: {seeds[0]}-{seeds[-1]} ({len(seeds)})\n"))

    # 1. checkpoints exist; final.pt = the checkpoint at the last step
    jobs = []
    for (learner, c), per in sorted(runs.items()):
        for s, (d, cfg) in sorted(per.items()):
            missing = [p for p in points if not os.path.exists(os.path.join(d, "checkpoints", f"step_{p:08d}.pt"))]
            if missing:
                raise CheckFailed(f"{d}: no checkpoint at {missing} (incomplete runs: decide the primary "
                                  f"point from the checkpoints that exist; not handled by this script)")
            last = os.path.join(d, "checkpoints", f"step_{cfg.total_steps:08d}.pt")
            if not os.path.exists(last) or not same_policy(last, os.path.join(d, "final.pt")):
                raise CheckFailed(f"{d}: final.pt is not the checkpoint at step {cfg.total_steps}")
            expect = dict(critic=cfg.critic, messages=cfg.messages, run_seed=s)
            jobs += [(os.path.join(d, "checkpoints", f"step_{p:08d}.pt"), seeds, p, expect) for p in points]
    print(f"checks passed: {len(jobs)} checkpoints exist, final.pt = last checkpoint in every run", flush=True)

    # 2. evaluate every checkpoint
    evals = run_pool(jobs, args.workers)
    for e in evals:
        save_eval(args.out, e)
        print(f"{e['learner']}-{e['condition']} seed {e['run_seed']} @ {e['steps']}: "
              + ", ".join(f"{m} {run_mean(r):.2f}" for m, r in e["modes"].items()), flush=True)

    # 3. determinism check at the check point against the stored IPPO / MAPPO test records
    stored = {"IPPO": stored_records(args.ippo_test), "MAPPO": stored_records(args.mappo_test)}
    n_checked = 0
    for e in evals:
        if e["steps"] != args.check_point:
            continue
        ref = stored[e["learner"]].get((e["condition"], e["run_seed"], args.check_point))
        if ref is None:
            raise CheckFailed(f"{e['learner']}-{e['condition']} seed {e['run_seed']}: no stored records at "
                              f"{args.check_point}")
        if set(ref) != set(e["modes"]):
            raise CheckFailed(f"{e['learner']}-{e['condition']} seed {e['run_seed']}: columns {sorted(e['modes'])} "
                              f"vs stored {sorted(ref)}")
        for m, recs in ref.items():
            diffs = records_match(recs[:len(seeds)], e["modes"][m])
            if diffs:
                raise CheckFailed(f"{e['learner']}-{e['condition']} seed {e['run_seed']} @ {args.check_point}, "
                                  f"{m}: differs from the stored records: {diffs[:5]}")
        n_checked += 1
    if n_checked != len(evals) // len(points):
        raise CheckFailed(f"check point {args.check_point}: {n_checked} runs checked, expected "
                          f"{len(evals) // len(points)}")
    print(f"check point {args.check_point}: all {n_checked} runs IDENTICAL to the stored records (every column)",
          flush=True)

    # 4. comparisons
    def at(learner, p):
        return [e for e in evals if e["learner"] == learner and e["steps"] == p]

    last = max(points)
    primary = compare_b_vs_a(at("IPPO", last))
    per_point = {lr: {p: dict(b_vs_a=compare_b_vs_a(at(lr, p)), b_vs_b_nomsg=compare_messages(at(lr, p)))
                      for p in points} for lr in ("IPPO", "MAPPO")}
    choices = {}
    for e in evals:
        cell = choices.setdefault(f"{e['learner']}-{e['condition']}", {}).setdefault(e["steps"], {})
        cell[e["run_seed"]] = e["choice_summary"]
    choice_means = {k: {p: {kind: mean_sd([t[kind]["hit"] for t in per.values() if t[kind]["hit"] is not None])
                            for kind in ("deliver", "request")} for p, per in v.items()} for k, v in choices.items()}
    curves = {}
    for (learner, c), per in sorted(runs.items()):
        ch = {s: curve_change(os.path.join(d, "eval.csv"), cfg) for s, (d, cfg) in sorted(per.items())}
        curves[f"{learner}-{c}"] = dict(per_run=ch, summary=mean_sd([v["change"] for v in ch.values()]),
                                        late=mean_sd([v["late"] for v in ch.values()]),
                                        early=mean_sd([v["early"] for v in ch.values()]))
    table_last = {}
    for lr in ("IPPO", "MAPPO"):
        for c in "AB":
            es = [e for e in at(lr, last) if e["condition"] == c]
            for m in es[0]["modes"]:
                table_last[f"{lr}-{c} {m}"] = across_runs([episode_summary(e["modes"][m]) for e in es])
    return dict(part="e2", status=STATUS, test_seeds=[seeds[0], seeds[-1], len(seeds)], points=list(points),
                check_point=args.check_point, primary_point=last, primary_ippo_b_vs_a=primary, per_point=per_point,
                points_table=dict(sample=points_table(evals, "sample"), greedy=points_table(evals, "greedy"),
                                  sample_nomsg=points_table(evals, "sample_nomsg")),
                choice_stats=choices, choice_means=choice_means, curve_change=curves, table_last=table_last)


# ----------------------------------------------------------------------------- markdown
def fmt(cell, nd=2) -> str:
    if cell is None or cell.get("mean") is None:
        return "–"
    s = f"{cell['mean']:.{nd}f}"
    if cell.get("sd") is not None:
        s += f" ± {cell['sd']:.{nd}f}"
    return s


def ci(c, nd=2) -> str:
    return f"[{c[0]:+.{nd}f}, {c[1]:+.{nd}f}]"


def _tests(L, comp, label, nd=3):
    if "welch" in comp:
        w = comp["welch"]
        L.append(f"- **Welch (primary):** {label} = {w['diff']:+.{nd}f}, 95% CI {ci(w['ci'], nd)}, t = {w['t']:.2f}, "
                 f"df = {w['df']:.1f}, p = {w['p']:.3f}")
    if "paired_by_seed" in comp:
        p = comp["paired_by_seed"]
        L.append(f"- Paired by run seed (secondary): mean difference {p['mean']:+.{nd}f}, 95% CI {ci(p['ci'], nd)}, "
                 f"t = {p['t']:.2f}, df = {p['df']}, p = {p['p']:.3f}")


def _masked(L, m):
    L += ["| run seed | mean d = sample − sample_nomsg | 95% CI | p |", "|---|---|---|---|"]
    for k, v in sorted(m["per_seed"].items(), key=lambda kv: int(kv[0])):
        L.append(f"| {k} | {v['mean']:+.3f} | {ci(v['ci'])} | {v['p']:.3f} |")
    if "combined" in m:
        c = m["combined"]
        L += ["", f"- Combined (t over the {c['n']} per-seed means, df = {c['df']}): {c['mean']:+.3f}, 95% CI "
                  f"{ci(c['ci'])}, p = {c['p']:.3f}"]


def _table(L, table):
    L += ["| policy | " + " | ".join(ROW_KEYS) + " |", "|---" * (len(ROW_KEYS) + 1) + "|"]
    for name, row in table.items():
        L.append(f"| {name} | " + " | ".join(fmt(row.get(k)) for k in ROW_KEYS) + " |")


def _per_seed(d):
    return ", ".join(f"{k}: {v:.2f}" for k, v in sorted(d.items(), key=lambda kv: int(kv[0])))


def markdown_e1(s: dict) -> str:
    L = [f"# E1 test results (test seeds {s['test_seeds'][0]}–{s['test_seeds'][1]})", "",
         "**Exploratory, unadjusted for multiple comparisons. The main conclusion stays the IPPO B vs A test comparison.** E1 = IPPO-B whose "
         "critic sees the observation without messages (the actor receives messages).", "",
         "Rows: mean ± SD across run seeds of each run's mean over the test episodes. IPPO rows: the stored IPPO test records.", ""]
    _table(L, s["table"])
    L += ["", "Per run seed (`sample`): IPPO-A " + _per_seed(s["IPPO_A"]) + "; E1 " + _per_seed(s["E1"]) +
          "; IPPO-B " + _per_seed(s["IPPO_B"]), "", "## IPPO-B − E1 (same method as the main comparison)", ""]
    _tests(L, s["ippo_b_minus_e1"], "IPPO-B − E1")
    L += ["", "## E1 − IPPO-A (same method as the main comparison)", ""]
    _tests(L, s["e1_minus_ippo_a"], "E1 − IPPO-A")
    r = s["reading"]
    L += ["", f"- IPPO-B − E1 CI above 0: {r['b_minus_e1_above_0']}, contains 0: {r['b_minus_e1_contains_0']}",
          f"- E1 − IPPO-A CI above 0: {r['e1_minus_a_above_0']}, contains 0: {r['e1_minus_a_contains_0']}", "",
          f"**Reading (fixed in advance): {r['reading']}.**", "",
          "## E1 vs E1 with messages masked (descriptive, paired per episode; distribution-shift caveat)", ""]
    _masked(L, s["e1_vs_e1_nomsg"])
    ev = s["explained_variance"]
    L += ["", "## Critic explained variance (descriptive, same method as for MAPPO, E1's own critic input)", "",
          f"Validation seeds {s['validation_seeds'][0]}–{s['validation_seeds'][1]}; mean ± SD over runs.", "",
          "| learner | carrier EV | picker EV |", "|---|---|---|"]
    for k, v in ev["reference_d31"].items():
        L.append(f"| {k} (reference) | {fmt(v['carrier'], 3)} | {fmt(v['picker'], 3)} |")
    L.append(f"| E1 | {fmt(ev['summary']['carrier'], 3)} | {fmt(ev['summary']['picker'], 3)} |")
    return "\n".join(L) + "\n"


def markdown_e2(s: dict) -> str:
    pts = s["points"]
    head = " | ".join(f"{p / 1e6:g}M" for p in pts)
    L = [f"# E2 test results (test seeds {s['test_seeds'][0]}–{s['test_seeds'][1]})", "",
         "**Exploratory, unadjusted for multiple comparisons. The main conclusion stays the IPPO B vs A test comparison.** "
         f"Checks passed: every column at {s['check_point'] / 1e6:g}M equals the stored IPPO / MAPPO test records.", "",
         f"## Primary E2 comparison: IPPO B − A at {s['primary_point'] / 1e6:g}M (same method as the main comparison)", "",
         "Per run seed: A " + _per_seed(s["primary_ippo_b_vs_a"]["A"]) + "; B " +
         _per_seed(s["primary_ippo_b_vs_a"]["B"]), ""]
    _tests(L, s["primary_ippo_b_vs_a"], "IPPO B − A")
    L += ["", "## Test deliveries vs training amount (descriptive; mean ± SD across run seeds)", "",
          f"| learner | column | {head} |", "|---|---|" + "---|" * len(pts)]
    for col in ("sample", "sample_nomsg", "greedy"):
        for k, per in s["points_table"][col].items():
            L.append(f"| {k} | {col} | " + " | ".join(fmt(per.get(str(p), per.get(p))) for p in pts) + " |")
    L += ["", "## B − A at every point (descriptive; Welch)", "",
          f"| learner | {head} |", "|---|" + "---|" * len(pts)]
    for lr, per in s["per_point"].items():
        cells = []
        for p in pts:
            w = per.get(str(p), per.get(p))["b_vs_a"]["welch"]
            cells.append(f"{w['diff']:+.2f} {ci(w['ci'])} p = {w['p']:.3f}")
        L.append(f"| {lr} | " + " | ".join(cells) + " |")
    L += ["", "## B vs B with messages masked at every point (descriptive; combined over seeds, distribution-shift caveat)", "",
          f"| learner | {head} |", "|---|" + "---|" * len(pts)]
    for lr, per in s["per_point"].items():
        cells = []
        for p in pts:
            c = per.get(str(p), per.get(p))["b_vs_b_nomsg"]["combined"]
            cells.append(f"{c['mean']:+.2f} {ci(c['ci'])} p = {c['p']:.3f}")
        L.append(f"| {lr} | " + " | ".join(cells) + " |")
    L += ["", "## Carrier choice statistics (descriptive; `sample`, mean ± SD across runs of the pooled fractions)", "",
          "Deliver-nearest (chance ≈ 0.167; scripted-A 1.000):", "", f"| learner | {head} |", "|---|" + "---|" * len(pts)]
    for k, per in s["choice_means"].items():
        L.append(f"| {k} | " + " | ".join(fmt(per.get(str(p), per.get(p))["deliver"], 3) for p in pts) + " |")
    L += ["", "Request-nearest (chance ≈ 0.53):", "", f"| learner | {head} |", "|---|" + "---|" * len(pts)]
    for k, per in s["choice_means"].items():
        L.append(f"| {k} | " + " | ".join(fmt(per.get(str(p), per.get(p))["request"], 3) for p in pts) + " |")
    L += ["", "## Curve change (descriptive): validation `sample` mean over the last 3 points minus the "
              "1.5–2.0M window (6 points)", "", "| learner | early | late | change | per run |", "|---|---|---|---|---|"]
    for k, v in s["curve_change"].items():
        per = ", ".join(f"{kk}: {vv['change']:+.2f}" for kk, vv in sorted(v["per_run"].items(), key=lambda x: int(x[0])))
        L.append(f"| {k} | {fmt(v['early'])} | {fmt(v['late'])} | {fmt(v['summary'])} | {per} |")
    L += ["", f"## Secondary metrics at {s['primary_point'] / 1e6:g}M (descriptive)", ""]
    _table(L, s["table_last"])
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("e1", "e2"), required=True)
    ap.add_argument("--e1", default="results/e1")
    ap.add_argument("--e2", default="results/e2")
    ap.add_argument("--ippo-test", default="results/test")
    ap.add_argument("--mappo-test", default="results/mappo_test")
    ap.add_argument("--ev-ref", default="results/mappo_test/summary.json")
    ap.add_argument("--out", default=None, help="default results/<part>_test")
    ap.add_argument("--points", type=lambda s: [int(x) for x in s.split(",")], default=list(E2_POINTS))
    ap.add_argument("--check-point", type=int, default=2_000_000)
    ap.add_argument("--n-seeds", type=int, default=len(TEST_SEEDS), help="first n test seeds (smoke tests only)")
    ap.add_argument("--n-val", type=int, default=len(VALIDATION_SEEDS), help="first n validation seeds (smoke tests)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-dirty", action="store_true", help="tests only: skip the clean-working-tree check")
    args = ap.parse_args(argv)
    args.out = args.out or f"results/{args.part}_test"
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.allow_dirty and _git("status", "--porcelain"):
        sys.exit("the working tree is not clean; commit first (test evaluation runs from a clean commit)")
    if os.path.exists(args.out):
        sys.exit(f"{args.out} already exists; choose another --out or move it away")
    os.makedirs(args.out)
    try:
        summary = evaluate_e1(args) if args.part == "e1" else evaluate_e2(args)
    except CheckFailed as exc:
        with open(os.path.join(args.out, "FAILED.txt"), "w") as f:
            f.write(str(exc) + "\n")
        sys.exit(f"STOPPED: {exc}")
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    summary = json.loads(json.dumps(summary, default=float))  # markdown from the saved form (str keys)
    md = markdown_e1(summary) if args.part == "e1" else markdown_e2(summary)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
