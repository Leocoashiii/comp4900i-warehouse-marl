"""Critic divergence (Report §4.6.2-4.6.3): median bootstrap value at the time limit V(o_T) vs the realized return, IPPO-A
and IPPO-B at 2/5/10/20x10^6; writes report/figures/data/S8_end_values.csv. Needs the raw results/ folder (checkpoints, train.csv), which is not in the repository."""
import csv
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.viz import divergence as D  # noqa: E402

VALUES = os.path.join("results", "critic_divergence", "values")
OUT = os.path.join("report", "figures", "data", "S8_end_values.csv")
HEADER = ["series", "run_seed", "step", "v_T_median", "v_T_n", "g_lo_mean", "g_lo_n"]


def rows(values: str = VALUES):
    out = []
    for c in "AB":
        for s in range(5):
            for step in D.CHECKPOINTS:
                z = np.load(os.path.join(values, f"IPPO_{c}_seed{s}_{step:08d}.npz"))
                vt, glo = z["v_T"][:, 3], z["g_lo"]
                out.append([f"IPPO-{c}", s, step, f"{float(np.median(vt)):.6g}", len(vt),
                            f"{float(glo.mean()):.6g}", len(glo)])
    return out


def main():
    os.chdir(ROOT)
    out = rows()
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(out)
    print(f"wrote {OUT} ({len(out)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
