"""Supervised probe (Report §4.4.4): trains the carrier actor network on scripted-A's choices (request and deliver
decisions) and prints how often it picks a nearest option on held-out pilot-seed states (stored output:
report/data/diagnosis/distance_probe.txt). Runs from the code alone (no stored results needed)."""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.agents.ippo import IPPOConfig, make_env  # noqa: E402
from src.agents.networks import CARRIER, FCNetwork, masked_logits  # noqa: E402
from src.agents.scripted import ScriptedPolicy, manhattan  # noqa: E402
from src.envs.actions import NONE, REQUESTED  # noqa: E402
from src.envs.status import carrying_of  # noqa: E402

TRAIN_SEEDS = range(40000, 41200)
SMALL = 5_141  # what seeds 40000-40199 give; reference only
TEST_SEEDS = range(30000, 30020)
MAX_SAMPLES = 30_000


def distance_features(env, i) -> np.ndarray:
    here = env.core.agent_rowcol(i)
    cells = env.amap.index_to_rowcol[CARRIER]
    scale = (env.grid_shape[0] - 1) + (env.grid_shape[1] - 1)
    return np.array([manhattan(c, here) / scale for c in cells], dtype=np.float32)


def collect(env, seeds):
    pol = ScriptedPolicy.from_env(env, use_messages=False)
    cells = env.amap.index_to_rowcol[CARRIER]
    wait = env.amap.wait(CARRIER)
    X, D, M, Y, NEAR, KIND = [], [], [], [], [], []
    deliveries = []
    for s in seeds:
        obs, need = env.reset(int(s))
        total = 0
        while True:
            decisions = {}
            for i in need:
                mask = env.mask(i)
                a = pol.act(obs[i], mask)
                decisions[i] = a
                if i >= env.n_carriers or env.dec.ctl[i].w_check:
                    continue
                carrying = carrying_of(env.core, i)
                options = [k for k in np.flatnonzero(mask) if k != wait]
                if carrying == NONE and len(options) >= 2:
                    kind = "request"
                elif carrying == REQUESTED:
                    kind = "deliver"
                else:
                    continue
                here = env.core.agent_rowcol(i)
                d = {k: manhattan(cells[k], here) for k in options}
                near = np.zeros(len(mask), dtype=bool)
                near[[k for k in options if d[k] == min(d.values())]] = True
                assert near[a], "scripted-A did not choose a nearest option"
                X.append(obs[i]); D.append(distance_features(env, i)); M.append(mask); Y.append(a)
                NEAR.append(near); KIND.append(kind)
            obs, r, truncated, info, need = env.step(decisions)
            total += r
            if truncated:
                break
        deliveries.append(total)
    return dict(x=np.array(X, np.float32), d=np.array(D, np.float32), mask=np.array(M), y=np.array(Y),
                near=np.array(NEAR), kind=np.array(KIND)), float(np.mean(deliveries))


def train_eval(train, test, use_dist: bool, seed: int, epochs=300, lr=1e-3, batch=256):
    def inputs(data):
        x = np.concatenate([data["x"], data["d"]], 1) if use_dist else data["x"]
        return torch.as_tensor(x)
    xtr, xte = inputs(train), inputs(test)
    mtr, mte = torch.as_tensor(train["mask"]), torch.as_tensor(test["mask"])
    ytr = torch.as_tensor(train["y"], dtype=torch.long)
    torch.manual_seed(seed)
    net = FCNetwork([xtr.shape[1], 128, 128, mtr.shape[1]])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    n = len(ytr)
    for _ in range(epochs):
        for idx in torch.randperm(n, generator=gen).split(batch):
            logits = masked_logits(net(xtr[idx]), mtr[idx])
            loss = torch.nn.functional.cross_entropy(logits, ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def acc(x, m, data):
        pred = masked_logits(net(x), m).argmax(1).numpy()
        hit = data["near"][np.arange(len(pred)), pred]
        exact = pred == data["y"]
        return {k: (float(hit[data["kind"] == k].mean()), float(exact[data["kind"] == k].mean()))
                for k in ("request", "deliver")}
    return acc(xtr, mtr, train), acc(xte, mte, test)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count-only", action="store_true")
    args = ap.parse_args()
    env = make_env(IPPOConfig(messages=False))
    train, dtr = collect(env, TRAIN_SEEDS)
    test, dte = collect(env, TEST_SEEDS)
    for name, data, dl in (("train", train, dtr), ("test", test, dte)):
        print(f"{name}: {len(data['y'])} samples (request {int((data['kind'] == 'request').sum())}, "
              f"deliver {int((data['kind'] == 'deliver').sum())}); scripted-A deliveries {dl:.2f}")
    train = {k: v[:MAX_SAMPLES] for k, v in train.items()}
    print(f"train used: {len(train['y'])} (request {int((train['kind'] == 'request').sum())}, "
          f"deliver {int((train['kind'] == 'deliver').sum())})")
    if args.count_only:
        return
    small = {k: v[:SMALL] for k, v in train.items()}
    for tag, data in (("30k (rule)", train), ("5k (reference)", small)):
        for use_dist in (False, True):
            label = f"{tag} " + ("139 + 54 distance" if use_dist else "139")
            res = [train_eval(data, test, use_dist, s) for s in (0, 1, 2)]
            for k in ("request", "deliver"):
                te = [r[1][k][0] for r in res]
                print(f"{label:34s} {k:8s} test nearest-acc mean {np.mean(te):.3f} (seeds {', '.join(f'{v:.3f}' for v in te)}); "
                      f"test exact {np.mean([r[1][k][1] for r in res]):.3f}; train nearest-acc {np.mean([r[0][k][0] for r in res]):.3f}")


if __name__ == "__main__":
    main()
