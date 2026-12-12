"""Critic divergence (Report §4.6.2-4.6.3): lists what the long-training checkpoints hold (policy, per-role Adam state,
training generator state). Needs the raw results/ folder (checkpoints, train.csv), which is not in the repository."""
import contextlib
import io
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.viz import divergence as D  # noqa: E402

OUT = os.path.join("results", "critic_divergence", "checkpoints.log")
POINTS = (2_000_000, 5_000_000, 10_000_000, 20_000_000)
EXPECTED_KEYS = {"config", "steps", "episodes", "policy", "optimizers", "train_gen"}


def inspect(path: str) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    per_update = cfg["epochs"] * cfg["minibatches"]
    updates = ck["steps"] // (cfg["horizon"] * cfg["episodes_per_update"])
    out = dict(keys=set(ck), steps=ck["steps"], episodes=ck["episodes"], n_policy=len(ck["policy"]),
               episodes_ok=ck["episodes"] * cfg["horizon"] == ck["steps"], train_gen=int(ck["train_gen"].numel()),
               roles={})
    for role, opt in ck["optimizers"].items():
        st = opt["state"]
        steps = {float(s["step"]) for s in st.values()}
        full = all({"step", "exp_avg", "exp_avg_sq"} <= set(s) for s in st.values())
        out["roles"][role] = dict(n_params=len(opt["param_groups"][0]["params"]), n_state=len(st), full=full,
                                  steps=steps, expected=updates * per_update, lr=opt["param_groups"][0]["lr"])
    return out


def main():
    os.chdir(ROOT)
    buf = io.StringIO()
    problems = 0
    with contextlib.redirect_stdout(buf):
        print("== (d) checkpoint contents of the 20 E2 runs (2/5/10/20M + final.pt)")
        for lrn, c, s in D.RUN_KEYS:
            d = D.run_dir("results", lrn, c, s)
            files = [os.path.join(d, "checkpoints", f"step_{p:08d}.pt") for p in POINTS] + [os.path.join(d, "final.pt")]
            for f in files:
                r = inspect(f)
                ok = (r["keys"] == EXPECTED_KEYS and r["episodes_ok"] and r["n_policy"] == 24
                      and all(x["full"] and x["n_state"] == x["n_params"] == 12 and x["steps"] == {x["expected"]}
                              for x in r["roles"].values()))
                problems += not ok
                roles = "; ".join(f"{k}: Adam {x['n_state']}/{x['n_params']} params, step {sorted(x['steps'])}, "
                                  f"lr {x['lr']}" for k, x in r["roles"].items())
                print(f"{'OK ' if ok else 'BAD'} {lrn}-{c} seed {s} {os.path.basename(f):20s} steps {r['steps']:>9d} "
                      f"episodes {r['episodes']:>6d} policy tensors {r['n_policy']} train_gen {r['train_gen']} bytes"
                      f" | {roles}")
        print(f"\nkeys in every checkpoint: {sorted(EXPECTED_KEYS)}")
        print("not saved: the global numpy RNG (the env reseeds it from the episode seed on every reset) and the "
              "global torch RNG (used only for the network init, before training: torch.manual_seed(run_seed))")
        print(f"checkpoints with a problem: {problems}")
    text = buf.getvalue()
    print(text, end="")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write(text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
