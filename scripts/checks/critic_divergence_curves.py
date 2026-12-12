"""Critic divergence (Report §4.6.2-4.6.3): value-loss onsets of the 20 long-training runs and the training/validation
metrics aligned to them; writes results/critic_divergence/*.csv and report/figures/data/S7_value_loss.csv, S7_onsets.csv.
Needs the raw results/ folder (checkpoints, train.csv), which is not in the repository."""
import contextlib
import csv
import io
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.viz import divergence as D  # noqa: E402
from src.viz import report_data as R  # noqa: E402

OUT = os.path.join("results", "critic_divergence")
FIGDATA = os.path.join("report", "figures", "data")
ROLE_METRICS = ("value_loss", "entropy", "approx_kl", "clip_frac", "wait_frac", "mean_tau", "decisions_per_ep")
RUN_METRICS = ("train/deliveries_mean",)
EVAL_METRIC = "sample/deliveries_mean"
WINDOWS = (("base_4_5M", None), ("pre_2_1M", (-2_000_000, -1_000_000)), ("pre_1_0M", (-1_000_000, 0)),
           ("post_0_1M", (0, 1_000_000)))


def fmt_step(s):
    return "-" if s is None else f"{s / 1e6:.3f}M"


def series_of(train, eval_, name):
    """(steps, smoothed) of one metric: train.csv columns rolling-median smoothed; eval.csv raw (one point per 0.5M)."""
    if name == EVAL_METRIC:
        return eval_["steps"], eval_[EVAL_METRIC]
    return train["steps"], R.rolling_median(train[name], D.WINDOW)


def metric_names():
    return [f"{r}/{m}" for r in D.ROLES for m in ROLE_METRICS] + list(RUN_METRICS) + [EVAL_METRIC]


def analyse(results="results"):
    onset_rows, align_rows, control_rows = [], [], []
    a_relations, b_departures = [], []
    run_onsets = {}
    for lrn, c, s in D.RUN_KEYS:
        d = D.run_dir(results, lrn, c, s)
        train = D.read_csv_columns(os.path.join(d, "train.csv"))
        eval_ = D.read_csv_columns(os.path.join(d, "eval.csv"))
        if train["steps"][-1] != 20_000_000:
            raise ValueError(f"{d}: train.csv does not reach 2e7")
        role_on = {}
        for role in D.ROLES:
            o = D.onsets(train["steps"], train[f"{role}/value_loss"])
            role_on[role] = o["onset"]
            onset_rows.append([f"{lrn}-{c}", s, role] + [o[k] for k in
                              ("onset", "first_above", "sustained_1M", "onset_sens", "first_above_sens")]
                              + [f"{o['max_rolling']:.6g}", f"{o['median_2M']:.6g}"])
        ro = D.run_onset(role_on)
        run_onsets[(lrn, c, s)] = (ro, role_on)
        rel = {}
        b_dep = {}
        for name in metric_names():
            st, sm = series_of(train, eval_, name)
            dep, direction = D.departure(st, sm)
            role = name.split("/")[0] if name.split("/")[0] in D.ROLES else "run"
            metric = name.split("/")[-1] if role != "run" else name
            if ro is not None:
                vals = []
                for wname, w in WINDOWS:
                    lo, hi = (4_000_000, 5_000_000) if w is None else (ro + w[0], ro + w[1])
                    vals.append(D.window_value(st, sm, lo, hi))
                r = D.relation(dep, ro)
                rel[(metric, role, direction)] = r
                align_rows.append([f"{lrn}-{c}", s, ro, name] + [f"{v:.6g}" for v in vals]
                                  + [dep, direction, r])
            elif lrn == "IPPO" and c == "B":
                b_dep[(metric, role, direction)] = dep is not None
                control_rows.append([f"{lrn}-{c}", s, name, dep, direction])
        if lrn == "IPPO" and c == "A":
            a_relations.append(rel)
        if lrn == "IPPO" and c == "B":
            b_departures.append(b_dep)
    return onset_rows, align_rows, control_rows, a_relations, b_departures, run_onsets


def slide_data(results="results", every=4):
    """Rolling medians of IPPO-A / IPPO-B value loss, both roles, every `every`-th update (as fig3)."""
    rows = []
    for c in ("A", "B"):
        for s in range(5):
            train = D.read_csv_columns(os.path.join(D.run_dir(results, "IPPO", c, s), "train.csv"))
            for role in D.ROLES:
                sm = R.rolling_median(train[f"{role}/value_loss"], D.WINDOW)[::every]
                st = train["steps"][::every]
                rows += [[f"IPPO-{c}", s, role, int(a), f"{b:.5g}"] for a, b in zip(st, sm)]
    return rows


def report(onset_rows, align_rows, control_rows, a_relations, b_departures, run_onsets, results="results"):
    print("== (a) value-loss onsets (rolling median over 21 updates; primary = stays above 1.0 to the end)")
    print("series   seed role     onset     first>1   sust>=1M  onset0.3  first>0.3 max_rolling median<=2M")
    for r in onset_rows:
        print(f"{r[0]:8s} {r[1]:4d} {r[2]:8s} " + " ".join(f"{fmt_step(x):>9s}" for x in r[3:8])
              + f" {r[8]:>11s} {r[9]:>9s}")
    print("\nrun onsets (earlier role):")
    for (lrn, c, s), (ro, role_on) in run_onsets.items():
        if ro is not None:
            print(f"  {lrn}-{c} seed {s}: {fmt_step(ro)} (carrier {fmt_step(role_on['carrier'])}, "
                  f"picker {fmt_step(role_on['picker'])})")
    print("\nvalidation (eval.csv sample/deliveries_mean): peak and first point after the peak below peak - 2")
    for (lrn, c, s), (ro, _) in run_onsets.items():
        if lrn == "IPPO" or ro is not None:
            ev = D.read_csv_columns(os.path.join(D.run_dir(results, lrn, c, s), "eval.csv"))
            k = int(np.argmax(ev[EVAL_METRIC]))
            peak, at = ev[EVAL_METRIC][k], int(ev["steps"][k])
            drop = next((int(st) for st, v in zip(ev["steps"], ev[EVAL_METRIC]) if st > at and v < peak - 2), None)
            print(f"  {lrn}-{c} seed {s}: peak {peak:.2f} at {fmt_step(at)}; drop point {fmt_step(drop)}; "
                  f"run onset {fmt_step(ro)}")
    print("\n== alignment of the diverged runs (rolling medians; windows relative to the run onset)")
    hdr = "series   seed onset     metric                         base4-5M   pre-2..-1  pre-1..0   post0..1   " \
          "departure  dir relation"
    print(hdr)
    for r in align_rows:
        print(f"{r[0]:8s} {r[1]:4d} {fmt_step(r[2]):9s} {r[3]:30s} "
              + " ".join(f"{float(x):10.4g}" for x in r[4:8])
              + f" {fmt_step(r[8]):>10s} {r[9]:+d}  {r[10]}")
    print("\n== IPPO-B control: departure steps after 5M (no onset)")
    for r in control_rows:
        if r[3] is not None:
            print(f"  {r[0]} seed {r[1]} {r[2]:30s} {fmt_step(r[3])} dir {r[4]:+d}")
    print("\n== H3 rule: entropy down / wait_frac either way, >= 0.25M before the run onset, in >= 4 of 5 "
          "IPPO-A runs, not shared by >= 4 of 5 IPPO-B runs")
    for s, rel in enumerate(a_relations):
        h3 = {k: v for k, v in rel.items() if k[0] == "wait_frac" or (k[0] == "entropy" and k[2] == -1)}
        print(f"  IPPO-A seed {s}: " + (", ".join(f"{k[1]}/{k[0]} dir {k[2]:+d}: {v}" for k, v in h3.items())
                                        or "no entropy-down / wait_frac departure"))
    shared = {k: sum(d.get(k, False) for d in b_departures) for k in set().union(*b_departures)}
    print("  IPPO-B runs with the same departure: "
          + ", ".join(f"{k[1]}/{k[0]} dir {k[2]:+d}: {n}" for k, n in sorted(shared.items()) if n))
    print(f"  H3 reading: {D.h3_reading(a_relations, b_departures)}")


def write(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([["" if x is None else x for x in r] for r in rows])


def main():
    os.chdir(ROOT)
    res = analyse()
    onset_rows, align_rows, control_rows, a_rel, b_dep, run_onsets = res
    write(os.path.join(OUT, "onsets.csv"), ["series", "run_seed", "role", "onset", "first_above", "sustained_1M",
                                            "onset_0.3", "first_above_0.3", "max_rolling", "median_to_2M"],
          onset_rows)
    write(os.path.join(OUT, "alignment.csv"), ["series", "run_seed", "run_onset", "metric"]
          + [w for w, _ in WINDOWS] + ["departure", "direction", "relation"], align_rows)
    write(os.path.join(OUT, "control_b.csv"), ["series", "run_seed", "metric", "departure", "direction"],
          control_rows)
    write(os.path.join(FIGDATA, "S7_value_loss.csv"), ["series", "run_seed", "role", "steps",
                                                       "value_loss_rolling_median_21"], slide_data())
    on = [[f"{lrn}-{c}", s, role, role_on[role], ro] for (lrn, c, s), (ro, role_on) in run_onsets.items()
          for role in D.ROLES if role_on[role] is not None]
    write(os.path.join(FIGDATA, "S7_onsets.csv"), ["series", "run_seed", "role", "onset", "run_onset"], on)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report(*res)
    text = buf.getvalue()
    print(text, end="")
    with open(os.path.join(OUT, "curves.log"), "w") as f:
        f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
