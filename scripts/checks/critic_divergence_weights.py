"""Critic divergence (Report §4.6.2-4.6.3): weight norms, largest singular values and Adam second moments of every layer
of the long-training checkpoints; writes results/critic_divergence/weights.csv. Needs the raw results/ folder (checkpoints, train.csv), which is not in the repository."""
import csv
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.viz import divergence as D  # noqa: E402

OUT = os.path.join("results", "critic_divergence", "weights.csv")
HEADER = ["series", "run_seed", "step", "role", "net", "layer", "frobenius", "spectral", "bias_norm",
          "adam_v_mean", "adam_v_max"]


def layer_rows(ck):
    """One row per (role, net, layer). Adam state ids follow net.parameters() order of RoleActorCritic:
    actor w0 b0 w2 b2 w4 b4, critic w0 b0 w2 b2 w4 b4 (ids 0-11)."""
    rows = []
    pol = ck["policy"]
    for role in ("carrier", "picker"):
        state = ck["optimizers"][role]["state"]
        for n_i, net in enumerate(("actor", "critic")):
            for l_i, layer in enumerate((0, 2, 4)):
                w = pol[f"nets.{role}.{net}.network.{layer}.weight"].double()
                b = pol[f"nets.{role}.{net}.network.{layer}.bias"].double()
                v = state[n_i * 6 + l_i * 2]["exp_avg_sq"].double()
                if v.shape != w.shape:
                    raise ValueError("Adam state order does not match the parameters")
                rows.append([role, net, layer, float(torch.linalg.matrix_norm(w)),
                             float(torch.linalg.matrix_norm(w, ord=2)), float(b.norm()),
                             float(v.mean()), float(v.max())])
    return rows


def main():
    os.chdir(ROOT)
    out = []
    for lrn, c, s in D.RUN_KEYS:
        for step in D.CHECKPOINTS:
            path = os.path.join(D.run_dir("results", lrn, c, s), "checkpoints", f"step_{step:08d}.pt")
            ck = torch.load(path, map_location="cpu", weights_only=False)
            out += [[f"{lrn}-{c}", s, step] + r for r in layer_rows(ck)]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows([[f"{x:.6g}" if isinstance(x, float) else x for x in r] for r in out])
    print(f"wrote {OUT} ({len(out)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
