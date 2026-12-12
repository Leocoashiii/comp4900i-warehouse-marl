"""Critic divergence (Report §4.6.2-4.6.3): applies the H1, H2, H4 and H5 rules to the outputs of the curves, values and
weights scripts; writes results/critic_divergence/report.log and summary.json. Needs the raw results/ folder (checkpoints, train.csv), which is not in the repository."""
import contextlib
import csv
import glob
import io
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.viz import divergence as D  # noqa: E402

BASE = os.path.join("results", "critic_divergence")
ROLES = ("carrier", "picker")
GAMMA = 0.99
TEST_RECORDS = ("test", "e1_test", "e2_test", "mappo_test", "p2")


def r_max(results="results", horizon=500):
    best = 0
    for d in TEST_RECORDS:
        for f in glob.glob(os.path.join(results, d, "**", "*.jsonl"), recursive=True):
            with open(f) as fh:
                for line in fh:
                    v = json.loads(line).get("deliveries")
                    if v is not None:
                        best = max(best, v)
    return best / horizon


def load_values(lrn, c, s, step):
    name = f"{lrn}_{c}_seed{s}_{step:08d}"
    z = np.load(os.path.join(BASE, "values", name + ".npz"))
    with open(os.path.join(BASE, "values", name + ".json")) as f:
        meta = json.load(f)
    out = {}
    for r_i, role in enumerate(ROLES):
        sel = z["role"] == r_i
        vt = z["v_T"]
        out[role] = dict(v=z["v"][sel], g=z["g"][sel], g_lo=z["g_lo"][sel], gae=z["gae"][sel],
                         t_frac=z["t_frac"][sel], kind=z["kind"][sel], team=z["team"][sel].astype(bool),
                         v_T=vt[vt[:, 2] == r_i, 3], grads=meta["grads"][role])
    out["deliveries"] = float(z["deliveries"].mean())
    out["obs_min"], out["obs_max"] = z["obs_min"], z["obs_max"]
    out["cobs_min"], out["cobs_max"] = z["cobs_min"], z["cobs_max"]
    return out


def load_onsets():
    on = {}
    with open(os.path.join(BASE, "onsets.csv"), newline="") as f:
        for r in csv.DictReader(f):
            on[(r["series"], int(r["run_seed"]), r["role"])] = int(r["onset"]) if r["onset"] else None
    return on


def load_weights():
    w = {}
    with open(os.path.join(BASE, "weights.csv"), newline="") as f:
        for r in csv.DictReader(f):
            w[(r["series"], int(r["run_seed"]), int(r["step"]), r["role"], r["net"], int(r["layer"]))] = r
    return w


def fstep(s):
    return "-" if s is None else f"{s / 1e6:g}M"


def model_stats(d, u):
    v, g, glo, gae, vt = d["v"], d["g"], d["g_lo"], d["gae"], d["v_T"]
    return dict(n=len(v), ev_g=D.explained_variance(g, v), ev_gae=D.explained_variance(gae, v),
                mean_v=float(v.mean()), mean_g=float(g.mean()), mean_glo=float(glo.mean()), mean_gae=float(gae.mean()),
                v_p01=float(np.percentile(v, 1)), v_p99=float(np.percentile(v, 99)),
                f_v200=float(D.outside(v).mean()), f_vU=float(D.outside(v, 0, u).mean()),
                f_gae200=float(D.outside(gae).mean()), f_g200=float(D.outside(g).mean()),
                f_vT200=float(D.outside(vt).mean()), med_vT=float(np.median(vt)),
                f_v_neg=float((v < 0).mean()),
                f_v_band=float(((v < glo) | (v > glo + GAMMA ** (500 * (1 - d["t_frac"])) * u)).mean()),
                mse_g=float(((v - g) ** 2).mean()), mse_gae=float(((v - gae) ** 2).mean()))


def main():
    os.chdir(ROOT)
    u = r_max() / (1 - GAMMA)
    onsets = load_onsets()
    vals = {(lrn, c, s, st): load_values(lrn, c, s, st) for lrn, c, s in D.RUN_KEYS for st in D.CHECKPOINTS}
    weights = load_weights()
    summary = dict(U=u, models={}, readings={})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print(f"U (plausible bound) = r_max / (1 - gamma) = {u:.3f}; strict bound [0, {D.STRICT_HI:g}]")
        # ------------------------------------------------------------------ (b) per model
        print("\n== (b) critic values on the validation seeds (mean over 5 runs; V = the checkpoint's own critic)")
        hdr = ("series  step role     deliv  EV(G)  EV(GAE)  meanV   meanG  meanGlo  V p1     V p99    "
               "V<0    V!in200 V!inU  GAE!in200 V_T!in200 medV_T  V!band")
        print(hdr)
        for lrn in ("IPPO", "MAPPO"):
            for c in "AB":
                for st in D.CHECKPOINTS:
                    for role in ROLES:
                        ms = [model_stats(vals[(lrn, c, s, st)][role], u) for s in range(5)]
                        for s, m in enumerate(ms):
                            summary["models"][f"{lrn}-{c}/{s}/{st}/{role}"] = m
                        m = {k: float(np.mean([x[k] for x in ms])) for k in ms[0]}
                        dl = np.mean([vals[(lrn, c, s, st)]["deliveries"] for s in range(5)])
                        print(f"{lrn}-{c:1s} {st / 1e6:4g}M {role:8s} {dl:5.2f} {m['ev_g']:6.2f} {m['ev_gae']:7.2f} "
                              f"{m['mean_v']:7.3g} {m['mean_g']:7.3g} {m['mean_glo']:7.3g} {m['v_p01']:8.3g} "
                              f"{m['v_p99']:8.3g} {m['f_v_neg']:5.3f} {m['f_v200']:6.3f}  {m['f_vU']:6.3f} "
                              f"{m['f_gae200']:8.3f} {m['f_vT200']:8.3f} {m['med_vT']:8.3g} {m['f_v_band']:6.3f}")
        print("\nper run, IPPO-A and MAPPO-A seed 0 (role onset in brackets):")
        for (lrn, c, seeds) in (("IPPO", "A", range(5)), ("MAPPO", "A", [0])):
            for s in seeds:
                for role in ROLES:
                    o = onsets[(f"{lrn}-{c}", s, role)]
                    line = []
                    for st in D.CHECKPOINTS:
                        m = summary["models"][f"{lrn}-{c}/{s}/{st}/{role}"]
                        line.append(f"{st / 1e6:g}M EV {m['ev_g']:+.2f} V[{m['v_p01']:.3g},{m['v_p99']:.3g}] "
                                    f"out200 {m['f_v200']:.2f} outU {m['f_vU']:.2f} GAEout {m['f_gae200']:.2f} "
                                    f"V_T med {m['med_vT']:.3g} out {m['f_vT200']:.2f}")
                    print(f"  {lrn}-{c} s{s} {role:7s} ({fstep(o)}): " + " | ".join(line))

        # ------------------------------------------------------------------ H1
        print("\n== H1 rule, per IPPO-A run and role")
        for role in ROLES:
            statuses = []
            for s in range(5):
                o = onsets[("IPPO-A", s, role)]
                st = {c: vals[("IPPO", "A", s, c)][role] for c in D.CHECKPOINTS}
                status = D.h1_run(st, o, u)
                statuses.append(status)
                c0, c1 = D.checkpoint_split(o)
                d1 = st[c1]
                band_hi = d1["g_lo"] + GAMMA ** (500 * (1 - d1["t_frac"])) * D.STRICT_HI  # per-decision, descriptive
                f_band = float(((d1["v"] < d1["g_lo"]) | (d1["v"] > band_hi)).mean())
                print(f"  {role} s{s}: onset {fstep(o)} c0 {fstep(c0)} c1 {fstep(c1)}: V out200 "
                      f"{D.outside(d1['v']).mean():.3f} (majority needed: > {D.H1_MAJORITY}), V out "
                      f"[G_lo, G_lo + g^(T-t) 200] {f_band:.3f} (descriptive), "
                      f"GAE out200 {D.outside(d1['gae']).mean():.3f}, same side "
                      f"{D.same_side_fraction(d1['v'], d1['gae']):.2f}, G_lo {np.mean(st[c0]['g_lo']):.3f} -> "
                      f"{np.mean(d1['g_lo']):.3f}, mean|V-G_lo| {np.mean(np.abs(d1['v'] - d1['g_lo'])):.3g} -> {status}")
            summary["readings"][f"H1/{role}"] = D.reading(statuses)
            print(f"  H1 {role}: {D.reading(statuses)} ({statuses})")
        st = {c: vals[("MAPPO", "A", 0, c)]["picker"] for c in D.CHECKPOINTS}
        print(f"  MAPPO-A s0 picker (single case): {D.h1_run(st, onsets[('MAPPO-A', 0, 'picker')], u)}")

        # ------------------------------------------------------------------ H2 + groups
        print("\n== H2 rule: EV(G) and teammate-dependent error ratio, IPPO-A vs IPPO-B by run seed")
        for role in ROLES:
            per_ckpt = []
            for st_ in (2_000_000, 5_000_000):
                statuses = []
                for s in range(5):
                    a, b = vals[("IPPO", "A", s, st_)][role], vals[("IPPO", "B", s, st_)][role]
                    ev_a, ev_b = D.explained_variance(a["g"], a["v"]), D.explained_variance(b["g"], b["v"])
                    ra = D.error_ratio((a["v"] - a["g"]) ** 2, a["team"])
                    rb = D.error_ratio((b["v"] - b["g"]) ** 2, b["team"])
                    statuses.append(D.h2_run(ev_a, ev_b, ra, rb))
                    print(f"  {role} {st_ / 1e6:g}M s{s}: EV A {ev_a:.3f} B {ev_b:.3f}; ratio A {ra:.2f} B {rb:.2f} "
                          f"(teammate share A {a['team'].mean():.2f} B {b['team'].mean():.2f}) -> {statuses[-1]}")
                per_ckpt.append(D.reading(statuses))
                print(f"  {role} {st_ / 1e6:g}M: {per_ckpt[-1]}")
            overall = per_ckpt[0] if per_ckpt[0] == per_ckpt[1] else "cannot judge"
            summary["readings"][f"H2/{role}"] = overall
            print(f"  H2 {role}: {overall}")
        print("\nsquared error vs G by decision type (mean over 5 runs: mean squared error; share of error / share of "
              "decisions)")
        for lrn in ("IPPO", "MAPPO"):
            for c in "AB":
                for st_ in D.CHECKPOINTS:
                    for role, kinds in (("carrier", D.CARRIER_TYPES), ("picker", D.PICKER_TYPES)):
                        cells = []
                        groups = [(k, lambda d, k=k: d["kind"] == k) for k in kinds]
                        if role == "picker":
                            groups += [("carrier_waiting", lambda d: d["team"]), ("none_waiting", lambda d: ~d["team"])]
                        for k, fn in groups:
                            mse, rat = [], []
                            for s in range(5):
                                d = vals[(lrn, c, s, st_)][role]
                                e2 = (d["v"] - d["g"]) ** 2
                                sel = fn(d)
                                mse.append(e2[sel].mean() if sel.any() else np.nan)
                                rat.append(D.error_ratio(e2, sel))
                            cells.append(f"{k} {np.nanmean(mse):.3g} ({np.nanmean(rat):.2f})")
                        print(f"  {lrn}-{c} {st_ / 1e6:4g}M {role:7s}: " + "; ".join(cells))

        # ------------------------------------------------------------------ H5 + time bins
        print("\n== H5 rule: V(o_T) vs decision V, and the error by t/T bin (vs GAE target)")
        for role in ROLES:
            statuses = []
            for s in range(5):
                o = onsets[("IPPO-A", s, role)]
                st = {c: vals[("IPPO", "A", s, c)][role] for c in D.CHECKPOINTS}
                status = D.h5_run(st, o)
                statuses.append(status)
                _, c1 = D.checkpoint_split(o)
                bins = D.time_bin_stats(st[c1]["t_frac"], (st[c1]["v"] - st[c1]["gae"]) ** 2)
                outs = " ".join(f"{c / 1e6:g}M V {D.outside(st[c]['v']).mean():.2f}/V_T "
                                f"{D.outside(st[c]['v_T']).mean():.2f}" for c in D.CHECKPOINTS)
                print(f"  {role} s{s} onset {fstep(o)} c1 {fstep(c1)}: out200 {outs}; at c1 median dist V "
                      f"{np.median(D.dist_outside(st[c1]['v'])):.3g} V_T {np.median(D.dist_outside(st[c1]['v_T'])):.3g}; "
                      "bins mse/err share/n share " + " | ".join(f"{b['mse']:.3g}/{b['err_share']:.2f}/{b['n_share']:.2f}"
                                                                 for b in bins) + f" -> {status}")
            summary["readings"][f"H5/{role}"] = D.reading(statuses)
            print(f"  H5 {role}: {D.reading(statuses)} ({statuses})")
        st = {c: vals[("MAPPO", "A", 0, c)]["picker"] for c in D.CHECKPOINTS}
        print(f"  MAPPO-A s0 picker (single case): {D.h5_run(st, onsets[('MAPPO-A', 0, 'picker')])}")
        print("  for comparison, IPPO-B at 20M (mean over runs) bins mse/err share/n share: " + " | ".join(
            f"{np.mean([D.time_bin_stats(vals[('IPPO', 'B', s, 20_000_000)][r]['t_frac'], (vals[('IPPO', 'B', s, 20_000_000)][r]['v'] - vals[('IPPO', 'B', s, 20_000_000)][r]['gae']) ** 2)[k]['mse'] for s in range(5)]):.3g}"
            for r in ROLES for k in range(3)))

        # ------------------------------------------------------------------ (c) weights + inputs, H4
        print("\n== (c) weight norms: Frobenius norm / its 2M value (mean over 5 runs; IPPO-A per run in brackets)")
        layers = [(r, n, l) for r in ROLES for n in ("actor", "critic") for l in (0, 2, 4)]
        ratios_a, ratios_b = {}, {}
        for (role, net, layer) in layers:
            cells = []
            for series in ("IPPO-A", "IPPO-B", "MAPPO-A", "MAPPO-B"):
                rr = {st_: [float(weights[(series, s, st_, role, net, layer)]["frobenius"])
                            / float(weights[(series, s, 2_000_000, role, net, layer)]["frobenius"]) for s in range(5)]
                      for st_ in D.CHECKPOINTS[1:]}
                txt = " ".join(f"{st_ / 1e6:g}M {np.mean(v):.2f}" for st_, v in rr.items())
                if series == "IPPO-A":
                    txt += " (20M: " + ",".join(f"{x:.2f}" for x in rr[20_000_000]) + ")"
                cells.append(f"{series} {txt}")
                for st_ in (5_000_000, 10_000_000):
                    key = (f"{role}.{net}.{layer}", st_)
                    if series == "IPPO-A":
                        ratios_a[key] = [rr[st_][s] for s in range(5) if onsets[("IPPO-A", s, role)] > st_]
                    if series == "IPPO-B":
                        ratios_b[key] = rr[st_]
            f2 = np.mean([float(weights[("IPPO-A", s, 2_000_000, role, net, layer)]["frobenius"]) for s in range(5)])
            print(f"  {role}.{net}.{layer} (2M norm {f2:.3g}): " + " | ".join(cells))
        print("\nspectral norm and Adam exp_avg_sq mean of the critic output layer (IPPO-A per run, 2/5/10/20M):")
        for role in ROLES:
            for s in range(5):
                rows = [weights[("IPPO-A", s, st_, role, "critic", 4)] for st_ in D.CHECKPOINTS]
                print(f"  {role} s{s}: spectral " + " ".join(f"{float(r['spectral']):.3g}" for r in rows)
                      + " | bias " + " ".join(f"{float(r['bias_norm']):.3g}" for r in rows)
                      + " | adam v " + " ".join(f"{float(r['adam_v_mean']):.2g}" for r in rows))
        omin = min(float(v["obs_min"].min()) for v in vals.values())
        omax = max(float(v["obs_max"].max()) for v in vals.values())
        cmin = min(float(v["cobs_min"].min()) for v in vals.values())
        cmax = max(float(v["cobs_max"].max()) for v in vals.values())
        in_range = omin >= 0 and omax <= 1 and cmin >= 0 and cmax <= 1
        print(f"\ninputs over all 80 models' decisions: observation [{omin:g}, {omax:g}], critic input [{cmin:g}, {cmax:g}]")
        print("pre-onset ratios used by H4 (IPPO-A runs before that role's onset):")
        for key, ra in ratios_a.items():
            print(f"  {key[0]} {key[1] / 1e6:g}M: A {['%.2f' % x for x in ra]} B {['%.2f' % x for x in ratios_b[key]]}")
        h4 = D.h4_reading(ratios_a, ratios_b, in_range)
        summary["readings"]["H4"] = h4
        print(f"  H4: {h4}")

        # ------------------------------------------------------------------ (e) gradients
        print("\n== (e) PPO-loss gradients on the validation decisions (median of one epoch's 4 minibatches; mean over "
              "5 runs, IPPO-A per run in brackets): |grad actor|, |grad critic|, clip coefficient, actor after clip")
        for lrn in ("IPPO", "MAPPO"):
            for c in "AB":
                for st_ in D.CHECKPOINTS:
                    cells = []
                    for role in ROLES:
                        gs = [vals[(lrn, c, s, st_)][role]["grads"] for s in range(5)]
                        m = {k: np.mean([g[k] for g in gs]) for k in gs[0]}
                        cells.append(f"{role} {m['g_actor']:.3g} / {m['g_critic']:.3g} / clip {m['clip_coef']:.3g} / "
                                     f"{m['g_actor_clipped']:.3g}"
                                     + (" [clip " + ",".join(f"{g['clip_coef']:.2g}" for g in gs) + "]"
                                        if (lrn, c) in (("IPPO", "A"), ("MAPPO", "A")) else ""))
                    print(f"  {lrn}-{c} {st_ / 1e6:4g}M: " + " | ".join(cells))
        print("\nreadings: " + json.dumps(summary["readings"]))
    text = buf.getvalue()
    print(text, end="")
    with open(os.path.join(BASE, "report.log"), "w") as f:
        f.write(text)
    with open(os.path.join(BASE, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())
