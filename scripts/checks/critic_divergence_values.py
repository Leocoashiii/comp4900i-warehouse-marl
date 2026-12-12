"""Critic divergence (Report §4.6.2-4.6.3): for the 80 long-training checkpoints, 20 validation episodes each, stores the
critic values, Monte Carlo and GAE targets, V(o_T) and one epoch's loss gradients in results/critic_divergence/values/.
Needs the raw results/ folder (checkpoints, train.csv), which is not in the repository."""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.agents.critic_ev import collect_eval_episodes  # noqa: E402
from src.agents.ippo import load_policy, make_critic_input, make_env  # noqa: E402
from src.agents.macro import EpisodeBuffer, episode_advantages  # noqa: E402
from src.envs.actions import DELIVERED, NONE, REQUESTED  # noqa: E402
from src.envs.status import carrying_of, is_waiting  # noqa: E402
from src.viz import divergence as D  # noqa: E402

OUT = os.path.join("results", "critic_divergence", "values")
SEEDS = tuple(range(10000, 10020))
LAM = 0.95


def decision_type(env, i, mask):
    """Carrier: decision types; picker: single / w_check / choose. Plus the teammate flag."""
    core = env.core
    ctl = env.dec.ctl[i]
    if i < env.n_carriers:
        carrying = carrying_of(core, i)
        if mask.sum() == 1:
            kind = "single"
        elif ctl.w_check:
            kind = {NONE: "w_check_load", DELIVERED: "w_check_unload", REQUESTED: "w_check_requested"}[carrying]
        else:
            kind = {NONE: "request", REQUESTED: "deliver", DELIVERED: "return"}[carrying]
        return kind, kind in D.TEAMMATE_CARRIER
    kind = "single" if mask.sum() == 1 else ("w_check" if ctl.w_check else "choose")
    return kind, any(is_waiting(core, j) for j in range(env.n_carriers))


def collect(env, policy, seed, gamma, critic_input):
    """Copy of `ippo.collect_episode` (same calls in the same order) plus per-decision metadata."""
    generator = torch.Generator().manual_seed(int(seed))
    buf = EpisodeBuffer(env.n_agents, gamma)
    meta = [[] for _ in range(env.n_agents)]
    obs, need = env.reset(seed)
    t = 0
    while True:
        decisions = {}
        for i in need:
            mask = env.mask(i)
            a, logp, v = policy.act(i, obs[i], mask, generator)
            cin = None
            if critic_input is not None:
                cin = critic_input(i)
                v = policy.value(i, cin)
            buf.decide(i, t, obs[i], mask, a, logp, v, critic_obs=cin)
            meta[i].append(decision_type(env, i, mask))
            decisions[i] = a
        obs, reward, truncated, info, need = env.step(decisions)
        buf.add_reward(t, reward)
        t += 1
        if truncated:
            if critic_input is None:
                values_T = {i: policy.value(i, obs[i]) for i in range(env.n_agents)}
            else:
                values_T = {i: policy.value(i, critic_input(i)) for i in range(env.n_agents)}
            buf.truncate(t, values_T)
            return buf, meta


def grad_stats(net, batch, cfg):
    """Part (e): the PPO loss on one epoch's four minibatches (shuffle seeded 0); backward only."""
    obs, mask, action, logp_old, adv, ret, cobs = batch
    n = len(obs)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    rows = []
    for idx in torch.chunk(perm, min(cfg.minibatches, n)):
        logp_all = net.dist_logits(obs[idx], mask[idx])
        logp = logp_all.gather(1, action[idx].unsqueeze(1)).squeeze(1)
        probs = logp_all.exp()
        entropy = -(torch.where(mask[idx], probs * logp_all, torch.zeros_like(probs))).sum(-1)
        values = net.value(cobs[idx])
        ratio = torch.exp(logp - logp_old[idx])
        a = adv[idx]
        surr = torch.min(ratio * a, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a)
        actor_loss = -surr.mean() - cfg.entropy_coef * entropy.mean()
        value_loss = (ret[idx] - values).pow(2).mean()
        net.zero_grad()
        (actor_loss + cfg.value_coef * value_loss).backward()
        ga = float(torch.sqrt(sum((p.grad ** 2).sum() for p in net.actor.parameters())))
        gc = float(torch.sqrt(sum((p.grad ** 2).sum() for p in net.critic.parameters())))
        total = (ga ** 2 + gc ** 2) ** 0.5
        coef = min(1.0, cfg.max_grad_norm / (total + 1e-6))  # as torch.nn.utils.clip_grad_norm_
        rows.append(dict(g_actor=ga, g_critic=gc, g_total=total, clip_coef=coef, g_actor_clipped=coef * ga,
                         value_loss=float(value_loss.detach()), ratio_max_dev=float((ratio - 1).abs().max().detach())))
    net.zero_grad()
    return {k: float(np.median([r[k] for r in rows])) for k in rows[0]}


def run_model(job):
    lrn, c, s, step = job
    torch.set_num_threads(1)
    path = os.path.join(D.run_dir("results", lrn, c, s), "checkpoints", f"step_{step:08d}.pt")
    policy, cfg = load_policy(path)
    env = make_env(cfg)
    critic_input = make_critic_input(cfg, env)
    bufs, metas = [], []
    for seed in SEEDS:
        b, m = collect(env, policy, seed, cfg.gamma, critic_input)
        bufs.append(b)
        metas.append(m)
    deliveries = [float(sum(tr.reward_raw for tr in b.traj[0])) for b in bufs]
    cols = {k: [] for k in ("role", "agent", "episode", "t_frac", "v", "g", "g_lo", "gae", "adv", "kind", "team")}
    v_T = []  # (episode, agent, role, V(o_T))
    obs_min = obs_max = cobs_min = cobs_max = None
    batches = {0: [], 1: []}
    for e, (b, m) in enumerate(zip(bufs, metas)):
        advs = episode_advantages(b, cfg.gamma, LAM)
        for i, traj in enumerate(b.traj):
            role = 0 if i < env.n_carriers else 1
            rewards = [tr.reward for tr in traj]
            taus = [tr.tau for tr in traj]
            vT = traj[-1].next_value
            v_T.append((e, i, role, vT))
            g = D.mc_returns(rewards, taus, cfg.gamma, vT)
            g_lo = D.mc_returns(rewards, taus, cfg.gamma, 0.0)
            adv, ret = advs[i]
            for k, tr in enumerate(traj):
                cols["role"].append(role)
                cols["agent"].append(i)
                cols["episode"].append(e)
                cols["t_frac"].append(tr.t / cfg.horizon)
                cols["v"].append(tr.value)
                cols["g"].append(g[k])
                cols["g_lo"].append(g_lo[k])
                cols["gae"].append(ret[k])
                cols["adv"].append(adv[k])
                cols["kind"].append(m[i][k][0])
                cols["team"].append(m[i][k][1])
                o = tr.obs
                obs_min = o.copy() if obs_min is None else np.minimum(obs_min, o)
                obs_max = o.copy() if obs_max is None else np.maximum(obs_max, o)
                co = tr.obs if tr.critic_obs is None else tr.critic_obs
                cobs_min = co.copy() if cobs_min is None else np.minimum(cobs_min, co)
                cobs_max = co.copy() if cobs_max is None else np.maximum(cobs_max, co)
                batches[role].append((tr.obs, tr.mask, tr.action, tr.logp, adv[k], ret[k], co))
    grads = {}
    for role, rows in batches.items():
        name = "carrier" if role == 0 else "picker"
        obs = torch.as_tensor(np.stack([r[0] for r in rows]), dtype=torch.float32)
        mask = torch.as_tensor(np.stack([r[1] for r in rows]), dtype=torch.bool)
        act = torch.as_tensor([r[2] for r in rows], dtype=torch.long)
        lp = torch.as_tensor([r[3] for r in rows], dtype=torch.float32)
        adv = torch.as_tensor([r[4] for r in rows], dtype=torch.float32)
        ret = torch.as_tensor([r[5] for r in rows], dtype=torch.float32)
        cobs = torch.as_tensor(np.stack([r[6] for r in rows]), dtype=torch.float32)
        grads[name] = grad_stats(policy.nets[name], (obs, mask, act, lp, adv, ret, cobs), cfg)
    name = f"{lrn}_{c}_seed{s}_{step:08d}"
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, name + ".npz"),
                        **{k: np.array(v) for k, v in cols.items()},
                        v_T=np.array(v_T, dtype=float), obs_min=obs_min, obs_max=obs_max,
                        cobs_min=cobs_min, cobs_max=cobs_max, deliveries=np.array(deliveries))
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(dict(learner=lrn, cond=c, seed=s, step=step, deliveries_mean=float(np.mean(deliveries)),
                       grads=grads), f, indent=1)
    return job, float(np.mean(deliveries))


def eval_value(lrn, c, s, step):
    ev = D.read_csv_columns(os.path.join(D.run_dir("results", lrn, c, s), "eval.csv"))
    k = np.flatnonzero(ev["steps"] == step)
    if len(k) != 1:
        raise ValueError(f"{lrn}-{c} seed {s}: no eval.csv row at {step}")
    return float(ev["sample/deliveries_mean"][k[0]])


def copy_check(lrn, c):
    """The instrumented copy gives exactly collect_eval_episodes' transitions (episode 10000, 2M checkpoint)."""
    policy, cfg = load_policy(os.path.join(D.run_dir("results", lrn, c, 0), "checkpoints", "step_02000000.pt"))
    ref = collect_eval_episodes(cfg, policy, [SEEDS[0]])[0]
    env = make_env(cfg)
    mine, _ = collect(env, policy, SEEDS[0], cfg.gamma, make_critic_input(cfg, env))
    for ta, tb in zip(ref.traj, mine.traj):
        assert len(ta) == len(tb)
        for a, b in zip(ta, tb):
            assert (a.t, a.action, a.tau, a.truncated) == (b.t, b.action, b.tau, b.truncated)
            assert (a.value, a.next_value, a.reward, a.logp) == (b.value, b.next_value, b.reward, b.logp)
            assert np.array_equal(a.obs, b.obs) and np.array_equal(a.mask, b.mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(1)
    for lrn in ("IPPO", "MAPPO"):
        for c in "AB":
            copy_check(lrn, c)
    print("copy check passed (IPPO/MAPPO x A/B, 2M, episode 10000)", flush=True)
    jobs = [(lrn, c, s, step) for lrn, c, s in D.RUN_KEYS for step in D.CHECKPOINTS]
    bad = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for (lrn, c, s, step), mean in pool.imap_unordered(run_model, jobs):
            ref = eval_value(lrn, c, s, step)
            ok = abs(mean - ref) < 1e-9
            bad += [] if ok else [(lrn, c, s, step, mean, ref)]
            print(f"{'OK ' if ok else 'BAD'} {lrn}-{c} seed {s} {step / 1e6:g}M deliveries {mean:.2f} "
                  f"(eval.csv {ref:.2f})", flush=True)
    if bad:
        with open(os.path.join(OUT, "FAILED.txt"), "w") as f:
            f.write("\n".join(map(str, bad)))
        print(f"DETERMINISM CHECK FAILED for {len(bad)} models", flush=True)
        return 1
    print("determinism check passed: all 80 models reproduce eval.csv", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
