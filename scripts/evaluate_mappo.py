"""Test evaluation of the MAPPO runs (Report §4.5): re-checks the IPPO-A test records, evaluates every MAPPO final model,
records carrier choices (deliver-nearest fractions), computes critic explained variance on the validation seeds, and
compares MAPPO B - A and MAPPO-A - IPPO-A. Writes commit.txt, runs/, choices/, summary.json and summary.md to --out."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents.choice_stats import (choice_summary, evaluate_with_choices, records_match,  # noqa: E402
                                     scripted_with_choices)
from src.agents.critic_ev import critic_ev  # noqa: E402
from src.agents.ippo import TEST_SEEDS, VALIDATION_SEEDS, IPPOConfig, _jsonable, load_policy, make_env  # noqa: E402
from src.agents.scripted import ScriptedPolicy  # noqa: E402
from src.agents.test_eval import (across_runs, compare_b_vs_a, compare_messages, compare_run_means,  # noqa: E402
                                  criterion_d, cross_learner_delta, mappo_reading, episode_summary, evaluate_run)

ROW_KEYS = ("deliveries", "duplicate_fraction", "claim_releases", "wasted_travel", "waiting_per_delivery",
            "return_delay_mean", "unreturned_at_T", "return_conflicts", "clashes", "L_full_mean")
ROLES = ("carrier", "picker")


class CheckFailed(RuntimeError):
    pass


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


def run_dirs(root: str, critic: str):
    """Run folders with a final.pt whose config has the expected critic; condition -> {run_seed: dir}."""
    out = {"A": {}, "B": {}}
    for p in sorted(Path(root).glob("*/final.pt")):
        _, cfg = load_policy(str(p))
        if cfg.critic != critic:
            raise CheckFailed(f"{p}: critic {cfg.critic!r}, expected {critic!r}")
        if cfg.run_seed in out[cfg.condition]:
            raise CheckFailed(f"{root}: run seed {cfg.run_seed} of condition {cfg.condition} twice")
        out[cfg.condition][cfg.run_seed] = str(p.parent)
    if not out["A"] or not out["B"]:
        raise CheckFailed(f"{root}: need final.pt runs of both conditions, found {out}")
    return out


def stored_sample(test_dir: str, run_dir: str, n: int):
    """The first n `sample` records of an IPPO run in the evaluate_test.py output."""
    recs = [r for r in load_jsonl(os.path.join(test_dir, "runs", os.path.basename(run_dir) + ".jsonl"))
            if r["mode"] == "sample"]
    return [{k: v for k, v in r.items() if k != "mode"} for r in recs[:n]]


def mean_deliveries(records) -> float:
    return float(np.mean([r["deliveries"] for r in records]))


def choice_pass(run_dir: str, seeds, reference, label: str):
    """`sample` pass with choice records; its episode records must equal `reference` cell by cell."""
    policy, cfg = load_policy(os.path.join(run_dir, "final.pt"))
    recs, choices = evaluate_with_choices(make_env(cfg), policy, seeds, greedy=False)
    diffs = records_match(reference, recs)
    if diffs:
        raise CheckFailed(f"{label}: recomputed `sample` records differ from the reference: {diffs[:5]}")
    print(f"{label}: {len(recs)} episodes IDENTICAL to the reference records; {len(choices)} counted carrier "
          f"decisions", flush=True)
    return choices


def evaluate(args) -> dict:
    seeds = TEST_SEEDS[:args.n_seeds]
    val_seeds = VALIDATION_SEEDS[:args.n_val]
    ippo, mappo = run_dirs(args.ippo, "local"), run_dirs(args.mappo, "state")
    out = args.out
    with open(os.path.join(out, "commit.txt"), "w") as f:
        f.write(f"{_git('rev-parse', 'HEAD')}\ngit status --porcelain:\n{_git('status', '--porcelain') or '(clean)'}\n"
                f"mappo runs: {args.mappo}\nippo runs: {args.ippo}\nippo test records: {args.ippo_test}\n"
                f"test seeds: {seeds[0]}-{seeds[-1]} ({len(seeds)})\n"
                f"validation seeds: {val_seeds[0]}-{val_seeds[-1]} ({len(val_seeds)})\n")

    # 1. IPPO-A: recompute `sample` with choice records, must equal the stored test records
    ippo_rec = {c: {s: stored_sample(args.ippo_test, d, len(seeds)) for s, d in ippo[c].items()} for c in "AB"}
    choices = {"IPPO-A": {}, "MAPPO-A": {}}
    for s, d in sorted(ippo["A"].items()):
        ch = choice_pass(d, seeds, ippo_rec["A"][s], f"IPPO-A seed {s}")
        choices["IPPO-A"][s] = ch
        write_jsonl(os.path.join(out, "choices", f"IPPO_{os.path.basename(d)}.jsonl"), ch)

    # 2. MAPPO test evaluation
    evals = []
    for c in "AB":
        for s, d in sorted(mappo[c].items()):
            e = evaluate_run(d, seeds)
            write_jsonl(os.path.join(out, "runs", f"{e['run']}.jsonl"),
                        ({"mode": m, **r} for m, recs in e["modes"].items() for r in recs))
            evals.append(e)
            print(f"MAPPO {e['run']}: " + ", ".join(f"{m} {mean_deliveries(r):.2f}" for m, r in e["modes"].items()),
                  flush=True)

    # 3. MAPPO-A choice records (checked against step 2's sample column) and scripted-A
    by_run = {(e["condition"], e["run_seed"]): e for e in evals}
    for s, d in sorted(mappo["A"].items()):
        ch = choice_pass(d, seeds, by_run[("A", s)]["modes"]["sample"], f"MAPPO-A seed {s}")
        choices["MAPPO-A"][s] = ch
        write_jsonl(os.path.join(out, "choices", f"MAPPO_{os.path.basename(d)}.jsonl"), ch)
    env_a = make_env(IPPOConfig(messages=False))
    _, ch_scripted = scripted_with_choices(env_a, ScriptedPolicy.from_env(env_a, use_messages=False).act, seeds)
    write_jsonl(os.path.join(out, "choices", "scripted-A.jsonl"), ch_scripted)
    choice_table = {learner: {s: choice_summary(ch) for s, ch in sorted(per.items())}
                    for learner, per in choices.items()}
    choice_table["scripted-A"] = {"-": choice_summary(ch_scripted)}

    # 4. critic explained variance on the validation seeds
    ev = {}
    for learner, runs in (("IPPO", ippo), ("MAPPO", mappo)):
        for c in "AB":
            per_run = {}
            for s, d in sorted(runs[c].items()):
                policy, cfg = load_policy(os.path.join(d, "final.pt"))
                per_run[s] = critic_ev(cfg, policy, val_seeds)
            ev[f"{learner}-{c}"] = dict(
                per_run={s: {r: v[r]["ev"] for r in ROLES} for s, v in per_run.items()},
                n_transitions={s: {r: v[r]["n"] for r in ROLES} for s, v in per_run.items()},
                summary={r: _ms([v[r]["ev"] for v in per_run.values()]) for r in ROLES})
            print(f"EV {learner}-{c}: " + ", ".join(f"{r} {ev[f'{learner}-{c}']['summary'][r]['mean']:.3f}"
                                                    for r in ROLES), flush=True)

    # 5. comparisons
    ippo_means = {c: {s: mean_deliveries(r) for s, r in ippo_rec[c].items()} for c in "AB"}
    mappo_means = {c: {e["run_seed"]: mean_deliveries(e["modes"]["sample"]) for e in evals if e["condition"] == c}
                   for c in "AB"}
    b_deliv = dict(IPPO_A=ippo_means["A"], MAPPO_A=mappo_means["A"]) | compare_run_means(ippo_means["A"],
                                                                                         mappo_means["A"])
    hit = {learner: {s: t["deliver"]["hit"] for s, t in choice_table[learner].items()}
           for learner in ("IPPO-A", "MAPPO-A")}
    crit = criterion_d(hit["IPPO-A"], hit["MAPPO-A"])
    reading = mappo_reading(b_deliv["welch"], crit["met"])
    delta = cross_learner_delta(*(list(m[c].values()) for m in (ippo_means, mappo_means) for c in "AB"))

    table = {}
    for c in "AB":
        table[f"IPPO-{c} sample"] = across_runs([episode_summary(r) for r in ippo_rec[c].values()])
    modes = {}
    for e in evals:
        for m, recs in e["modes"].items():
            modes.setdefault((e["condition"], m), []).append(episode_summary(recs))
    for (c, m), sums in sorted(modes.items()):
        table[f"MAPPO-{c} {m}"] = across_runs(sums)

    return dict(status="exploratory (D31.6); the main conclusion stays D27",
                test_seeds=[seeds[0], seeds[-1], len(seeds)], validation_seeds=[val_seeds[0], val_seeds[-1],
                                                                                len(val_seeds)],
                mappo_runs=[e["run"] for e in evals], table=table,
                comparison_a_B_vs_A=compare_b_vs_a(evals), comparison_a_B_vs_B_nomsg=compare_messages(evals),
                comparison_b_deliveries=b_deliv, choice_stats=choice_table, criterion_d=crit, reading=reading,
                explained_variance=ev, delta_message_effect=delta)


def _ms(xs):
    xs = [float(x) for x in xs]
    return dict(mean=float(np.mean(xs)), sd=float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0, n=len(xs))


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


def _tests(lines, comp, label, nd=3):
    if "welch" in comp:
        w = comp["welch"]
        lines.append(f"- **Welch (primary):** {label} = {w['diff']:+.{nd}f}, 95% CI {ci(w['ci'], nd)}, "
                     f"t = {w['t']:.2f}, df = {w['df']:.1f}, p = {w['p']:.3f}")
    if "paired_by_seed" in comp:
        p = comp["paired_by_seed"]
        lines.append(f"- Paired by run seed (secondary): mean difference {p['mean']:+.{nd}f}, 95% CI "
                     f"{ci(p['ci'], nd)}, t = {p['t']:.2f}, df = {p['df']}, p = {p['p']:.3f}")


def markdown(s: dict) -> str:
    L = [f"# MAPPO test results (test seeds {s['test_seeds'][0]}–{s['test_seeds'][1]})", "",
         "**Exploratory, unadjusted for multiple comparisons. The main conclusion stays the IPPO B vs A test comparison.**", "",
         "Rows: mean ± SD **across run seeds** of each run's mean over the test episodes. IPPO rows are the stored IPPO "
         "test records (IPPO-A recomputed and identical).", "",
         "| policy | " + " | ".join(ROW_KEYS) + " |", "|---" * (len(ROW_KEYS) + 1) + "|"]
    for name, row in s["table"].items():
        L.append(f"| {name} | " + " | ".join(fmt(row.get(k)) for k in ROW_KEYS) + " |")

    a = s["comparison_a_B_vs_A"]
    L += ["", "## Comparison (a): MAPPO B vs MAPPO A (same method as the main comparison, `sample`)", "",
          "Per run seed: A " + ", ".join(f"{k}: {v:.2f}" for k, v in sorted(a["A"].items())) + "; B " +
          ", ".join(f"{k}: {v:.2f}" for k, v in sorted(a["B"].items())), ""]
    _tests(L, a, "MAPPO-B − MAPPO-A")
    m = s["comparison_a_B_vs_B_nomsg"]
    L += ["", "### MAPPO-B vs MAPPO-B with messages masked (paired per episode; distribution-shift caveat)", "",
          "| run seed | mean d = sample − sample_nomsg | 95% CI | p |", "|---|---|---|---|"]
    for k, v in sorted(m["per_seed"].items()):
        L.append(f"| {k} | {v['mean']:+.3f} | {ci(v['ci'])} | {v['p']:.3f} |")
    if "combined" in m:
        c = m["combined"]
        L += ["", f"- **Combined (t over the {c['n']} per-seed means, df = {c['df']}):** {c['mean']:+.3f}, "
                  f"95% CI {ci(c['ci'])}, p = {c['p']:.3f}"]

    b = s["comparison_b_deliveries"]
    L += ["", "## Comparison (b): MAPPO-A vs IPPO-A (weak-signal hypothesis)", "", "### Deliveries", "",
          "Per run seed: IPPO-A " + ", ".join(f"{k}: {v:.2f}" for k, v in sorted(b["IPPO_A"].items())) +
          "; MAPPO-A " + ", ".join(f"{k}: {v:.2f}" for k, v in sorted(b["MAPPO_A"].items())), ""]
    _tests(L, b, "MAPPO-A − IPPO-A")
    L += ["", "### Carrier choice statistics (`sample`, test seeds; pooled per run)", "",
          "| learner | run seed | deliver-nearest | chance | n | request-nearest | chance | n | return-nearest | n |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for learner, per in s["choice_stats"].items():
        for k, t in per.items():
            cells = []
            for kind in ("deliver", "request"):
                x = t[kind]
                cells += ["–", "–", "0"] if x["n"] == 0 else [f"{x['hit']:.3f}", f"{x['chance']:.3f}", str(x["n"])]
            r = t["return"]
            cells += ["–" if r["n"] == 0 else f"{r['hit']:.3f}", str(r["n"])]
            L.append(f"| {learner} | {k} | " + " | ".join(cells) + " |")
    d = s["criterion_d"]
    w = d["welch"]
    L += ["", f"- Deliver-nearest (primary): IPPO-A mean {d['ippo_mean']:.3f}, MAPPO-A mean {d['mappo_mean']:.3f}; "
              f"Welch MAPPO-A − IPPO-A = {w['diff']:+.3f}, 95% CI {ci(w['ci'], 3)}, p = {w['p']:.3f}",
          f"- **Criterion D** (CI above 0: {d['ci_above_0']}; MAPPO-A mean ≥ {d['threshold']:.2f}: "
          f"{d['mean_at_least_threshold']}): **{'met' if d['met'] else 'not met'}**"]
    r = s["reading"]
    L += [f"- Deliveries CI above 0: {r['deliveries_ci_above_0']}", "",
          f"**Reading (fixed in advance): {r['reading']}.**"]
    L += [f"- Note: {n}." for n in r["notes"]]

    L += ["", "## Critic explained variance (descriptive)", "",
          f"Validation seeds {s['validation_seeds'][0]}–{s['validation_seeds'][1]}, stochastic, all macro transitions "
          "per role; target = λ = 1 Monte Carlo discounted return, bootstrapped only at T. Mean ± SD over runs.", "",
          "| learner | carrier EV | picker EV |", "|---|---|---|"]
    for k, v in s["explained_variance"].items():
        L.append(f"| {k} | {fmt(v['summary']['carrier'], 3)} | {fmt(v['summary']['picker'], 3)} |")

    x = s["delta_message_effect"]
    mm = x["means"]
    L += ["", "## Message effect in the two learners (descriptive only; n = 5 per cell, low power)", "",
          f"IPPO B − A = {mm['IPPO-B'] - mm['IPPO-A']:+.3f}; MAPPO B − A = {mm['MAPPO-B'] - mm['MAPPO-A']:+.3f}; "
          f"Δ = {x['delta']:+.3f}, 95% CI {ci(x['ci'], 3)} (SE {x['se']:.3f}, Welch–Satterthwaite df {x['df']:.1f}). "
          "Not a test: never read as \"the messages help more / less with MAPPO\"."]
    return "\n".join(L) + "\n"


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mappo", default="results/mappo")
    ap.add_argument("--ippo", default="results/main")
    ap.add_argument("--ippo-test", default="results/test")
    ap.add_argument("--out", default="results/mappo_test")
    ap.add_argument("--n-seeds", type=int, default=len(TEST_SEEDS),
                    help="use only the first n test seeds (smoke tests; the report uses all 100)")
    ap.add_argument("--n-val", type=int, default=len(VALIDATION_SEEDS),
                    help="use only the first n validation seeds for EV (smoke tests; the report uses all 20)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if os.path.exists(args.out):
        sys.exit(f"{args.out} already exists; choose another --out or move it away")
    os.makedirs(args.out)
    try:
        summary = evaluate(args)
    except CheckFailed as exc:
        with open(os.path.join(args.out, "FAILED.txt"), "w") as f:
            f.write(str(exc) + "\n")
        sys.exit(f"STOPPED: {exc}")
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    md = markdown(summary)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
