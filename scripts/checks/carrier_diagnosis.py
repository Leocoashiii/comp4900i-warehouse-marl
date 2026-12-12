"""Carrier update diagnosis (Report §4.4.4): restores a 2x10^6-trial checkpoint and replays real training updates to
compare the logged approx_kl with the exact per-update KL of the carrier policy, per sample type.
Needs the raw results/ folder (checkpoints, train.csv), which is not in the repository."""

import argparse
import copy
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.agents.ippo import IPPOConfig, IPPOTrainer, training_episode_seed  # noqa: E402
from src.agents.macro import EpisodeBuffer  # noqa: E402
from src.agents.networks import CARRIER, PICKER  # noqa: E402
from src.agents.ppo import RoleBatch, ppo_update  # noqa: E402
from src.envs.actions import DELIVERED, NONE, REQUESTED  # noqa: E402
from src.envs.status import carrying_of  # noqa: E402

TYPES = ("single", "w_check_load", "w_check_unload", "request", "deliver", "return")


def sample_type(env, i, mask) -> str:
    if mask.sum() == 1:
        return "single"
    c, carrying = env.dec.ctl[i], carrying_of(env.core, i)
    if c.w_check:
        return {NONE: "w_check_load", DELIVERED: "w_check_unload"}[carrying]
    return {NONE: "request", REQUESTED: "deliver", DELIVERED: "return"}[carrying]


def kind_of(env, i) -> str:
    """Type ignoring the number of valid actions (for the cross table)."""
    c, carrying = env.dec.ctl[i], carrying_of(env.core, i)
    if c.w_check:
        return {NONE: "w_check_load", DELIVERED: "w_check_unload"}[carrying]
    return {NONE: "request", REQUESTED: "deliver", DELIVERED: "return"}[carrying]


def restore(ckpt_path: str) -> IPPOTrainer:
    ck = torch.load(ckpt_path, weights_only=False)
    cfg = IPPOConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in ck["config"].items()})
    cfg = IPPOConfig(**{**cfg.__dict__, "save_checkpoints": False})
    tr = IPPOTrainer(cfg, out_dir=None)
    tr.policy.load_state_dict(ck["policy"])
    for k, o in tr.optimizers.items():
        o.load_state_dict(ck["optimizers"][k])
    tr.train_gen.set_state(ck["train_gen"])
    tr.steps, tr.episodes = ck["steps"], ck["episodes"]
    return tr


def collect_instrumented(tr: IPPOTrainer):
    """Copy of IPPOTrainer.collect / collect_episode, plus per-decision metadata."""
    bufs, metas = [], []
    for _ in range(tr.cfg.episodes_per_update):
        seed = training_episode_seed(tr.cfg.run_seed, tr.episodes)
        env, policy = tr.env, tr.policy
        buf = EpisodeBuffer(env.n_agents, tr.cfg.gamma)
        meta = [[] for _ in range(env.n_agents)]
        obs, need = env.reset(seed)
        t = 0
        while True:
            decisions = {}
            for i in need:
                mask = env.mask(i)
                a, logp, v = policy.act(i, obs[i], mask, tr.train_gen)
                buf.decide(i, t, obs[i], mask, a, logp, v)
                meta[i].append(dict(type=sample_type(env, i, mask), kind=kind_of(env, i),
                                    n_valid=int(mask.sum())))
                decisions[i] = a
            obs, reward, truncated, info, need = env.step(decisions)
            buf.add_reward(t, reward)
            t += 1
            if truncated:
                buf.truncate(t, {i: policy.value(i, obs[i]) for i in range(env.n_agents)})
                break
        bufs.append(buf)
        metas.append(meta)
        tr.episodes += 1
        tr.steps += tr.cfg.horizon
    return bufs, metas


def carrier_meta(tr, metas):
    """Metadata in the row order of IPPOTrainer.role_batches for the carrier role."""
    out = []
    for meta in metas:
        for i, m in enumerate(meta):
            if tr.policy.role(i) == CARRIER:
                out.extend(m)
    return out


def _norm(params):
    gs = [p.grad.detach().pow(2).sum() for p in params if p.grad is not None]
    return float(torch.sqrt(torch.stack(gs).sum())) if gs else 0.0


def ppo_update_logged(net, optimizer, batch: RoleBatch, *, epochs, minibatches, clip, entropy_coef,
                      value_coef, max_grad_norm, generator):
    """Copy of src.agents.ppo.ppo_update (same ops, same order) + grad-norm logging."""
    n = len(batch)
    adv = batch.adv
    if n > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    metrics = defaultdict(list)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=generator)
        for idx in torch.chunk(perm, min(minibatches, n)):
            logp_all = net.dist_logits(batch.obs[idx], batch.mask[idx])
            logp = logp_all.gather(1, batch.action[idx].unsqueeze(1)).squeeze(1)
            probs = logp_all.exp()
            entropy = -(torch.where(batch.mask[idx], probs * logp_all, torch.zeros_like(probs))).sum(-1)
            values = net.value(batch.obs[idx])
            ratio = torch.exp(logp - batch.logp[idx])
            a = adv[idx]
            surr1 = ratio * a
            surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * a
            actor_loss = -torch.min(surr1, surr2).mean() - entropy_coef * entropy.mean()
            value_loss = (batch.ret[idx] - values).pow(2).mean()
            loss = actor_loss + value_coef * value_loss
            optimizer.zero_grad()
            loss.backward()
            ga, gc = _norm(net.actor.parameters()), _norm(net.critic.parameters())
            metrics["gn_actor"].append(ga)
            metrics["gn_critic"].append(gc)
            metrics["clip_coef"].append(min(1.0, max_grad_norm / (np.hypot(ga, gc) + 1e-6)))
            if max_grad_norm:
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
            optimizer.step()
            with torch.no_grad():
                log_ratio = logp - batch.logp[idx]
                metrics["loss"].append(loss.item())
                metrics["actor_loss"].append(actor_loss.item())
                metrics["value_loss"].append(value_loss.item())
                metrics["entropy"].append(entropy.mean().item())
                metrics["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
                metrics["clip_frac"].append(((ratio - 1).abs() > clip).float().mean().item())
    return {k: float(np.mean(v)) for k, v in metrics.items()}, metrics, adv


@torch.no_grad()
def dist(net, batch):
    lp = net.dist_logits(batch.obs, batch.mask)
    return lp, lp.exp()


@torch.no_grad()
def exact_kl(lp_old, lp_new, mask):
    p = lp_old.exp()
    return torch.where(mask, p * (lp_old - lp_new), torch.zeros_like(p)).sum(-1)


@torch.no_grad()
def entropy_of(lp, mask):
    return -torch.where(mask, lp.exp() * lp, torch.zeros_like(lp)).sum(-1)


def subset(batch: RoleBatch, keep: torch.Tensor) -> RoleBatch:
    return RoleBatch(*(getattr(batch, f)[keep] for f in ("obs", "mask", "action", "logp", "adv", "ret")))


def read_train_row(run_dir, steps):
    with open(os.path.join(run_dir, "train.csv")) as f:
        for r in csv.DictReader(f):
            if int(r["steps"]) == steps:
                return r
    return None


def analyse_checkpoint(run_dir, ckpt_steps, n_updates, acc):
    tr = restore(os.path.join(run_dir, "checkpoints", f"step_{ckpt_steps:08d}.pt"))
    c = tr.cfg
    kw = dict(epochs=c.epochs, minibatches=c.minibatches, clip=c.clip, entropy_coef=c.entropy_coef,
              value_coef=c.value_coef, max_grad_norm=c.max_grad_norm)
    fidelity = []
    for _ in range(n_updates):
        bufs, metas = collect_instrumented(tr)
        batches = tr.role_batches(bufs)
        cb, meta = batches[CARRIER], carrier_meta(tr, metas)
        assert len(meta) == len(cb)
        net, opt = tr.policy.nets[CARRIER], tr.optimizers[CARRIER]
        net0 = copy.deepcopy(net)
        opt_state0 = copy.deepcopy(opt.state_dict())
        gen_state0 = tr.train_gen.get_state()

        lp_old, _ = dist(net0, cb)
        # rollout log-probs must equal the restored policy's (ratio == 1 at the start)
        assert torch.allclose(lp_old.gather(1, cb.action[:, None]).squeeze(1), cb.logp, atol=1e-5)

        # the real update (copy of ppo_update, same generator) -> continues the training run
        stats, mb, adv_norm = ppo_update_logged(net, opt, cb, generator=tr.train_gen, **kw)
        ppo_update(tr.policy.nets[PICKER], tr.optimizers[PICKER], batches[PICKER], generator=tr.train_gen, **kw)
        row = read_train_row(run_dir, tr.steps)
        if row is not None:
            fidelity.append(max(abs(stats[k] - float(row[f"carrier/{k}"]))
                                for k in ("loss", "actor_loss", "entropy", "approx_kl", "clip_frac")))

        lp_new, _ = dist(net, cb)
        kl = exact_kl(lp_old, lp_new, cb.mask)
        ent = entropy_of(lp_old, cb.mask)
        types = np.array([m["type"] for m in meta])
        kinds = np.array([m["kind"] for m in meta])
        nval = np.array([m["n_valid"] for m in meta])
        for t in TYPES:
            sel = types == t
            acc["n"][t] += int(sel.sum())
            acc["n_valid"][t] += float(nval[sel].sum())
            acc["abs_adv"][t] += float(cb.adv[sel].abs().sum())
            acc["abs_adv_norm"][t] += float(adv_norm[sel].abs().sum())
            acc["entropy"][t] += float(ent[sel].sum())
            acc["kl"][t] += float(kl[sel].sum())
        for k in set(kinds):
            acc["cross"][(k, "single")] += int(((kinds == k) & (types == "single")).sum())
            acc["cross"][(k, "multi")] += int(((kinds == k) & (types != "single")).sum())
        acc["total"] += len(cb)
        acc["reported_kl"].append(stats["approx_kl"])
        acc["final_kl_all"].append(float(kl.mean()))
        multi = torch.as_tensor(types != "single")
        acc["final_kl_multi"].append(float(kl[multi].mean()))
        acc["single_share"].append(float((types == "single").mean()))
        acc["gn_actor"].extend(mb["gn_actor"])
        acc["gn_critic"].extend(mb["gn_critic"])
        acc["clip_coef"].extend(mb["clip_coef"])
        acc["adv_mean_single"].append(float(cb.adv[~multi].mean()) if (~multi).any() else 0.0)

        # (b) same update on copies, without the 1-valid-action samples
        net_b = copy.deepcopy(net0)
        opt_b = torch.optim.Adam(net_b.parameters(), lr=c.lr)
        opt_b.load_state_dict(opt_state0)
        gen_b = torch.Generator()
        gen_b.set_state(gen_state0)
        cb_multi = subset(cb, multi)
        _, _, _ = ppo_update_logged(net_b, opt_b, cb_multi, generator=gen_b, **kw)
        lp_b, _ = dist(net_b, cb_multi)
        acc["final_kl_multi_dropped"].append(float(exact_kl(lp_old[multi], lp_b, cb_multi.mask).mean()))
    return fidelity


def report(name, acc):
    print(f"\n=== {name} ===")
    n_tot = acc["total"]
    print(f"carrier samples: {n_tot}")
    print(f"{'type':16s} {'share':>6s} {'n_valid':>7s} {'|adv|':>7s} {'|adv|n':>7s} {'entropy':>7s} {'KL':>9s}")
    for t in TYPES:
        n = acc["n"][t]
        if n == 0:
            print(f"{t:16s} {0:6.3f}")
            continue
        print(f"{t:16s} {n / n_tot:6.3f} {acc['n_valid'][t] / n:7.2f} {acc['abs_adv'][t] / n:7.3f} "
              f"{acc['abs_adv_norm'][t] / n:7.3f} {acc['entropy'][t] / n:7.3f} {acc['kl'][t] / n:9.5f}")
    print("cross (kind: single / multi):",
          {k: (acc["cross"][(k, "single")], acc["cross"][(k, "multi")])
           for k in sorted({k for k, _ in acc["cross"]})})
    m = lambda k: float(np.mean(acc[k]))  # noqa: E731
    print(f"single share {m('single_share'):.3f}; reported approx_kl {m('reported_kl'):.5f}; "
          f"final exact KL all {m('final_kl_all'):.5f}; multi-action samples {m('final_kl_multi'):.5f}; "
          f"same update without single samples {m('final_kl_multi_dropped'):.5f}")
    print(f"grad norm before clip: actor median {np.median(acc['gn_actor']):.3f}, critic median "
          f"{np.median(acc['gn_critic']):.3f}; clip active in {np.mean(np.array(acc['clip_coef']) < 1):.2f} "
          f"of minibatches, median clip coef {np.median(acc['clip_coef']):.3f}; "
          f"mean raw adv of single samples {m('adv_mean_single'):+.4f}")


def new_acc():
    return dict(n=defaultdict(int), n_valid=defaultdict(float), abs_adv=defaultdict(float),
                abs_adv_norm=defaultdict(float), entropy=defaultdict(float), kl=defaultdict(float),
                cross=defaultdict(int), total=0, reported_kl=[], final_kl_all=[], final_kl_multi=[],
                final_kl_multi_dropped=[], single_share=[], gn_actor=[], gn_critic=[], clip_coef=[],
                adv_mean_single=[])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ckpts", default="0,500000,1000000,1900000")
    ap.add_argument("--updates", type=int, default=5)
    args = ap.parse_args()
    for run in args.runs:
        for s in [int(x) for x in args.ckpts.split(",")]:
            acc = new_acc()
            fid = analyse_checkpoint(run, s, args.updates, acc)
            report(f"{os.path.basename(run.rstrip('/'))} from checkpoint {s} ({args.updates} updates); "
                   f"fidelity max |diff| vs train.csv = {max(fid) if fid else float('nan'):.2e}", acc)


if __name__ == "__main__":
    main()
