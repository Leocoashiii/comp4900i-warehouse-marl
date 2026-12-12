"""Report figures (Report Figures 2-4: --only 4, 6, 2 3): writes report/figures/figN_<name>.{pdf,png} and the plotted
numbers to report/figures/data/figN_<name>.csv; every number is cross-checked against the stored summaries.
Figures 2 and 4 need only report/data; figures 3 and 6 also need the raw results/ (not in the repository)."""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.viz import report_data as R  # noqa: E402

COLOR = {"IPPO": "#257de0", "MAPPO": "#f47230", "E1": "#257de0"}
REF = "#6b7280"
INK = "#1d2430"
MUTED = "#5f6b7a"
GRID = "#e3e6ea"
SERIES = ("IPPO-A", "IPPO-B", "MAPPO-A", "MAPPO-B")
SIZE = (11.0, 6.2)

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 16, "axes.titleweight": "bold", "axes.labelsize": 14,
    "xtick.labelsize": 12.5, "ytick.labelsize": 12.5, "legend.fontsize": 12, "axes.edgecolor": "#9aa3ae",
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-", "axes.axisbelow": True,
    "legend.frameon": False, "savefig.facecolor": "white", "figure.facecolor": "white",
})


def learner(series: str) -> str:
    return series.split("-")[0]


def cond(series: str) -> str:
    return series.split("-")[1]


def line_style(series: str) -> dict:
    return dict(color=COLOR[learner(series)], ls="--" if cond(series) == "A" else "-", lw=2.2)


def marker_style(series: str, size: float = 10) -> dict:
    c = COLOR[learner(series)]
    filled = cond(series) != "A"
    return dict(marker="s" if series == "E1" else "o", ms=size, mec=c, mew=2.0, mfc=c if filled else "white",
                ls="none")


def save(fig, out: str, name: str) -> None:
    os.makedirs(out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}/{name}.pdf / .png")


def ref_lines(ax, refs, side: str = "left", min_gap: float = 0.045, x: float = 0.01, below: bool = False) -> None:
    """Grey dashed reference lines with labels just above them (left or right end); lines closer than min_gap
    (fraction of the y range) share one label."""
    y0, y1 = ax.get_ylim()
    groups = []
    for name, y in sorted(refs, key=lambda t: t[1]):
        ax.axhline(y, color=REF, ls=(0, (5, 4)), lw=1.3, zorder=1)
        if groups and (y - groups[-1][1][-1]) / (y1 - y0) < min_gap:
            groups[-1][0].append(name)
            groups[-1][1].append(y)
        else:
            groups.append(([name], [y]))
    for names, ys in groups:
        label = " / ".join(f"{n} {v:.2f}" if v >= 1 else f"{n} {v:.3f}" for n, v in zip(names, ys))
        ax.text(x if side == "left" else 1 - x, min(ys) if below else max(ys), label,
                transform=ax.get_yaxis_transform(), ha=side, va="top" if below else "bottom", fontsize=11, color=REF)


def titled(ax, title: str, sub: str) -> None:
    """Bold title with a one-line grey subtitle under it, both left-aligned over the axes."""
    ax.set_title(title, loc="left", pad=30)
    ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=11, color=MUTED, va="bottom")


def series_legend(ax, loc="upper left", extra=(), **kw) -> None:
    handles = [Line2D([], [], **line_style(s), **{k: v for k, v in marker_style(s, 8).items() if k != "ls"},
                      label=s) for s in SERIES]
    ax.legend(handles=list(handles) + list(extra), loc=loc, **kw)


# ----------------------------------------------------------------------------- 1
def fig1(out: str, data: str) -> None:
    curves = R.validation_curves(data)
    refs = R.references(data)
    fig, ax = plt.subplots(figsize=SIZE)
    rows = []
    for s in SERIES:
        steps, vals = curves[s]
        x = steps / 1e6
        mean, lo, hi = vals.mean(0), vals.min(0), vals.max(0)
        ax.fill_between(x, lo, hi, color=COLOR[learner(s)], alpha=0.10 if cond(s) == "A" else 0.16, lw=0)
        ax.plot(x, mean, **line_style(s), label=s)
        rows += [[s, int(st), round(m, 4), round(a, 4), round(b, 4)] for st, m, a, b in zip(steps, mean, lo, hi)]
    ax.axvline(2, color=MUTED, lw=1.0, zorder=1)
    ax.text(2.15, 0.02, "main budget (2M)", color=MUTED, fontsize=11, va="bottom",
            transform=ax.get_xaxis_transform())
    ax.set_xlim(0, 20.3)
    lowest = min(curves[s][1].min() for s in SERIES)
    ax.set_ylim(min(5, np.floor(lowest) - 0.5), 15)
    ref_lines(ax, [("heuristic", refs["heuristic"]["deliveries"]), ("scripted-B", refs["scripted-B"]["deliveries"]),
                   ("scripted-A", refs["scripted-A"]["deliveries"])], min_gap=0.03, x=0.125)
    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel("Deliveries per episode")
    titled(ax, "Validation deliveries during long training (E2)",
           "mean of 5 run seeds, band = min\u2013max; validation seeds 10000\u201310019; "
           "grey lines: references on the test seeds")
    ax.legend(loc="lower center", ncol=2)  # the space under the curves; MAPPO-A seed 0 dips at the right
    save(fig, out, "fig1_validation_curves")
    R.write_csv(os.path.join(out, "data", "fig1_validation_curves.csv"),
                ["series", "steps", "mean", "min", "max"], rows)


# ----------------------------------------------------------------------------- 2
def fig2(out: str, data: str) -> None:
    pts = R.test_points(data)
    refs = R.references(data)
    fig, ax = plt.subplots(figsize=SIZE)
    dodge = dict(zip(SERIES, (-0.21, -0.07, 0.07, 0.21)))
    rows = []
    for s in SERIES:
        xs, means = [], []
        for j, p in enumerate(R.POINTS):
            vals = pts[s][p]
            x = j + dodge[s]
            ax.plot([x] * 5, vals, **{**marker_style(s, 5), "alpha": 0.55, "mew": 1.2})
            xs.append(x)
            means.append(np.mean(vals))
            rows += [[s, p, "seed", k, v] for k, v in zip(R.SEEDS, vals)] + [[s, p, "mean", "", round(means[-1], 4)]]
        ax.plot(xs, means, **{**line_style(s), "lw": 1.6}, zorder=3)
        ax.plot(xs, means, **marker_style(s, 11), zorder=4)
    ax.set_xticks(range(len(R.POINTS)), [f"{p // 1_000_000}M" for p in R.POINTS])
    ax.set_xlim(-0.45, len(R.POINTS) - 0.35)
    ax.set_ylim(5, 15)
    ref_lines(ax, [("heuristic", refs["heuristic"]["deliveries"]), ("scripted-B", refs["scripted-B"]["deliveries"]),
                   ("scripted-A", refs["scripted-A"]["deliveries"])], min_gap=0.03)
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Test deliveries per episode")
    titled(ax, "Test deliveries vs training amount (E2)",
           "large marker = mean of 5 run seeds, small = one run seed (100 test episodes each, seeds "
           "20000\u201320099)")
    series_legend(ax, loc="lower left", ncol=2)  # keeps the collapsed MAPPO-A seed at 20M visible
    save(fig, out, "fig2_test_vs_training")
    R.write_csv(os.path.join(out, "data", "fig2_test_vs_training.csv"),
                ["series", "steps", "kind", "run_seed", "test_deliveries"], rows)


# ----------------------------------------------------------------------------- 3
def fig3(out: str, results: str, every: int = 4, window: int = 21) -> None:
    vl = R.value_loss(results)
    fig, axes = plt.subplots(1, 2, figsize=(SIZE[0], SIZE[1]), sharey=True)
    rows = []
    for ax, lrn in zip(axes, R.LEARNERS):
        for c in R.CONDITIONS:
            s = f"{lrn}-{c}"
            for seed, (steps, vals) in vl[s].items():
                sm = R.rolling_median(vals, window)[::every]
                st = steps[::every]
                ax.plot(st / 1e6, sm, **{**line_style(s), "lw": 1.5}, alpha=0.9)
                rows += [[s, seed, int(a), f"{b:.5g}"] for a, b in zip(st, sm)]  # 5 significant digits
        ax.set_yscale("log")
        ax.grid(True, which="major", axis="y")
        ax.axvline(2, color=MUTED, lw=1.0, zorder=1)
        ax.set_xlim(0, 20.3)
        ax.set_xlabel("Training steps (millions)")
        ax.set_title(lrn, loc="left", color=COLOR[lrn])
        ax.legend(handles=[Line2D([], [], **{**line_style(f"{lrn}-A"), "lw": 1.8}, label=f"{lrn}-A (5 runs)"),
                           Line2D([], [], **{**line_style(f"{lrn}-B"), "lw": 1.8}, label=f"{lrn}-B (5 runs)")],
                  loc="upper left")
    axes[0].set_ylabel("Carrier critic value loss (log)")
    fig.suptitle("Carrier critic value loss during training (E2)", x=0.065, ha="left", fontsize=16,
                 fontweight="bold", y=1.02)
    fig.text(0.065, 0.955, f"one line per run; rolling median over {window} updates "
                           f"(≈ {window * 5000 / 1e5:.2g}×10⁵ steps); grey line = 2M main budget",
             fontsize=11, color=MUTED)
    save(fig, out, "fig3_carrier_value_loss")
    R.write_csv(os.path.join(out, "data", "fig3_carrier_value_loss.csv"),
                ["series", "run_seed", "steps", f"value_loss_rolling_median_{window}"], rows)


# ----------------------------------------------------------------------------- 4
def fig4(out: str, data: str) -> None:
    groups, diffs = R.budget_2m(data)
    refs = R.references(data)
    fig = plt.figure(figsize=(SIZE[0] + 2.4, SIZE[1]))
    ax = fig.add_axes([0.065, 0.17, 0.43, 0.68])
    bx = fig.add_axes([0.70, 0.17, 0.25, 0.68])
    order = ("IPPO-A", "E1", "IPPO-B", "MAPPO-A", "MAPPO-B")
    jitter = np.array([-0.16, -0.10, -0.04, 0.02, 0.08]) - 0.12
    rows = []
    for j, g in enumerate(order):
        vals = np.array(groups[g])
        style = marker_style(g if g != "E1" else "E1-B")
        if g == "E1":
            style.update(marker="s")
        ax.plot(j + jitter, vals, **{**style, "ms": 6, "alpha": 0.55, "mew": 1.2})
        m, sd = vals.mean(), vals.std(ddof=1)
        ax.errorbar([j + 0.14], [m], yerr=[sd], fmt="none", ecolor=style["mec"], elinewidth=2, capsize=5)
        ax.plot([j + 0.14], [m], **{**style, "ms": 11})
        ax.text(j + 0.14, m + sd + 0.06, f"{m:.2f}", ha="center", va="bottom", fontsize=11.5, color=INK)
        rows += [["group", g, k, v, "", "", ""] for k, v in zip(R.SEEDS, vals)]
    ax.set_xticks(range(len(order)), list(order))
    ax.set_xlim(-0.55, len(order) - 0.45)
    ax.set_ylim(7, 10.2)
    ax.set_ylabel("Test deliveries per episode")
    titled(ax, "Test deliveries at 2\u00d710\u2076 steps", "dots = run seeds 0\u20134, marker = mean \u00b1 SD")
    ax.text(0, -0.13, "E1 = condition B with a critic that does not see the messages. References (off "
                      f"scale): scripted-A {refs['scripted-A']['deliveries']:.2f}, heuristic "
                      f"{refs['heuristic']['deliveries']:.2f}", transform=ax.transAxes, fontsize=10.5, color=MUTED,
            va="top")

    ys = np.arange(len(diffs))[::-1]
    for y, d in zip(ys, diffs):
        col = INK if d["main"] else MUTED
        bx.plot([d["lo"], d["hi"]], [y, y], color=col, lw=3.2 if d["main"] else 2.0, solid_capstyle="round")
        bx.plot([d["diff"]], [y], marker="o", ms=11 if d["main"] else 9, color=col, mec="white", mew=1.5)
        bx.text(d["hi"] + 0.06, y, f"{d['diff']:+.2f}  [{d['lo']:+.2f}, {d['hi']:+.2f}]", va="center",
                fontsize=11.5, color=col, fontweight="bold" if d["main"] else "normal")
        rows.append(["difference", d["label"], "", "", round(d["diff"], 4), round(d["lo"], 4), round(d["hi"], 4)])
    bx.axvline(0, color=REF, lw=1.3)
    bx.set_yticks(ys, [f"{d['label']}\n(primary)" if d["main"] else d["label"] for d in diffs])
    for t, d in zip(bx.get_yticklabels(), diffs):
        t.set_fontweight("bold" if d["main"] else "normal")
        t.set_color(INK if d["main"] else MUTED)
    bx.set_xlim(-0.6, 2.5)
    bx.grid(True, axis="x")
    bx.grid(False, axis="y")
    bx.set_xlabel("Difference in test deliveries (Welch 95% CI, 5 runs each)")
    titled(bx, "Throughput differences", "Top row = primary comparison; others exploratory")
    save(fig, out, "fig4_budget_2m")
    R.write_csv(os.path.join(out, "data", "fig4_budget_2m.csv"),
                ["kind", "name", "run_seed", "test_deliveries", "diff", "ci_lo", "ci_hi"], rows)


# ----------------------------------------------------------------------------- 5
def fig5(out: str, results: str) -> None:
    hr = R.headroom(results)
    fig, ax = plt.subplots(figsize=SIZE)
    styles = {"heuristic": dict(marker="D", ms=10, mfc=INK, mec=INK),
              "scripted-A": dict(marker="o", ms=11, mfc="white", mec=REF, mew=2.2),
              "scripted-B": dict(marker="o", ms=11, mfc=REF, mec=REF, mew=2.2)}
    dodge = {"heuristic": -0.18, "scripted-A": 0.0, "scripted-B": 0.18}
    rows = []
    labels = {"S0": "2 carriers\n+ 1 picker", "S1": "2 carriers\n+ 2 pickers", "S2": "3 carriers\n+ 2 pickers"}
    for j, key in enumerate(R.HEADROOM_SETTINGS):
        for name, (m, sd, n) in hr[key].items():
            x = j + dodge[name]
            ax.errorbar([x], [m], yerr=[sd], fmt="none", ecolor=styles[name]["mec"], elinewidth=1.8, capsize=4)
            ax.plot([x], [m], ls="none", **styles[name])
            rows.append([key[0], key[1], name, round(m, 4), round(sd, 4), n])
    ax.set_xticks(range(len(R.HEADROOM_SETTINGS)),
                  [f"{s}, R = {r}\n{labels[s]}" + ("\n(main setting)" if s == "S0" else "")
                   for s, r in R.HEADROOM_SETTINGS])
    ax.set_xlim(-0.5, len(R.HEADROOM_SETTINGS) - 0.5)
    ax.set_ylabel("Deliveries per episode")
    titled(ax, "Headroom pilot: reference policies in larger settings",
           "mean \u00b1 SD over 20 pilot episodes (seeds 30000\u201330019); no setting met the selection rule, "
           "S0 kept")
    ax.legend(handles=[Line2D([], [], ls="none", label=n, **styles[n]) for n in styles], loc="upper left", ncol=3)
    lo = min(m - sd for v in hr.values() for m, sd, _ in v.values())
    hi = max(m + sd for v in hr.values() for m, sd, _ in v.values())
    ax.set_ylim(np.floor(lo) - 0.5, np.ceil(hi) + 2.0)
    save(fig, out, "fig5_headroom")
    R.write_csv(os.path.join(out, "data", "fig5_headroom.csv"),
                ["setting", "R", "policy", "deliveries_mean", "deliveries_sd", "episodes"], rows)


# ----------------------------------------------------------------------------- 6
SECONDARY_TITLES = {"duplicate_fraction": "Duplicate request choices (fraction)",
                    "waiting_per_delivery": "Waiting steps per delivery",
                    "return_delay_mean": "Return delay (steps)",
                    "clashes": "Clashes per episode"}


def fig6(out: str, results: str, data: str) -> None:
    sec = R.secondary(results, data)
    refs = R.references(data)
    fig, axes = plt.subplots(2, 2, figsize=(SIZE[0] + 1.0, SIZE[1] + 2.4))
    dodge = dict(zip(SERIES, (-0.21, -0.07, 0.07, 0.21)))
    points = (2_000_000, 20_000_000)
    rows = []
    for ax, metric in zip(axes.flat, R.SECONDARY):
        for s in SERIES:
            xs, means = [], []
            for j, p in enumerate(points):
                vals = sec[s][p][metric]
                x = j + dodge[s]
                ax.plot([x] * 5, vals, **{**marker_style(s, 4.5), "alpha": 0.55, "mew": 1.1})
                xs.append(x)
                means.append(np.mean(vals))
                rows += [[metric, s, p, k, v] for k, v in zip(R.SEEDS, vals)]
            ax.plot(xs, means, **{**line_style(s), "lw": 1.4}, zorder=3)
            ax.plot(xs, means, **marker_style(s, 9), zorder=4)
        ax.set_xticks([0, 1], ["2M", "20M"])
        ax.set_xlim(-0.45, 1.75)
        ax.set_ylim(bottom=0)
        ax.set_title(SECONDARY_TITLES[metric], loc="left", fontsize=14)
        ax.margins(y=0.12)
        rl = [(n, refs[n][metric]) for n in ("heuristic", "scripted-B") if metric in refs[n]]
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
        ref_lines(ax, rl, min_gap=0.06, below=metric == "waiting_per_delivery")
    fig.text(0.01, 0.995, "Secondary metrics at 2M and 20M training steps (test seeds; lower is better)",
             fontsize=16, fontweight="bold", va="top")
    fig.text(0.01, 0.955, "large marker = mean of 5 run seeds, small = one run seed; grey lines = references "
                          "(the heuristic has no duplicate fraction)", fontsize=11, color=MUTED, va="top")
    handles = [Line2D([], [], **line_style(s), **{k: v for k, v in marker_style(s, 8).items() if k != "ls"},
                      label=s) for s in SERIES]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=4, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.88), h_pad=2.0, w_pad=2.5)
    save(fig, out, "fig6_secondary_metrics")
    R.write_csv(os.path.join(out, "data", "fig6_secondary_metrics.csv"),
                ["metric", "series", "steps", "run_seed", "value"], rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", type=int, nargs="*", help="figure numbers to draw (default all)")
    ap.add_argument("--out", default=os.path.join("report", "figures"))
    ap.add_argument("--data", default=os.path.join("report", "data"))
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    todo = {1: lambda: fig1(args.out, args.data), 2: lambda: fig2(args.out, args.data),
            3: lambda: fig3(args.out, args.results), 4: lambda: fig4(args.out, args.data),
            5: lambda: fig5(args.out, args.results), 6: lambda: fig6(args.out, args.results, args.data)}
    for k in (args.only or sorted(todo)):
        todo[k]()


if __name__ == "__main__":
    main()
