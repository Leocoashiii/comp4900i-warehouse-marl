"""Explained variance of a trained critic (Report §4.5): EV = 1 - Var(G - V) / Var(G) on validation episodes, with
V the critic's value at each decision and G the lambda = 1 Monte Carlo return (bootstrapped with V at T only)."""

from typing import Dict, List, Sequence

import numpy as np
import torch

from src.agents.ippo import IPPOConfig, collect_episode, make_critic_input, make_env
from src.agents.macro import EpisodeBuffer, Transition
from src.agents.networks import IPPOPolicy


def mc_returns(traj: List[Transition], gamma: float) -> np.ndarray:
    """lambda = 1 returns of one agent's closed transitions (time order), bootstrapped only at T."""
    if not traj:
        return np.zeros(0)
    if not traj[-1].truncated or any(tr.tau is None for tr in traj):
        raise ValueError("the trajectory must be closed at T (call truncate() first)")
    out = np.zeros(len(traj))
    g = traj[-1].next_value
    for k in reversed(range(len(traj))):
        g = traj[k].reward + gamma ** traj[k].tau * g
        out[k] = g
    return out


def explained_variance(returns, values) -> float:
    """1 - Var(G - V) / Var(G) (population variances); nan if Var(G) = 0."""
    g, v = np.asarray(returns, float), np.asarray(values, float)
    var_g = g.var()
    return float(1.0 - (g - v).var() / var_g) if var_g > 0 else float("nan")


def collect_eval_episodes(cfg: IPPOConfig, policy: IPPOPolicy, seeds: Sequence[int]) -> List[EpisodeBuffer]:
    """Stochastic episodes (sampling generator seeded by the episode seed) and the model's own critic input (obs for IPPO, state for MAPPO)."""
    env = make_env(cfg)
    critic_input = make_critic_input(cfg, env)
    return [collect_episode(env, policy, int(s), cfg.gamma, torch.Generator().manual_seed(int(s)), critic_input)
            for s in seeds]


def critic_ev(cfg: IPPOConfig, policy: IPPOPolicy, seeds: Sequence[int]) -> Dict:
    """EV per role over all macro transitions of the episodes, plus n and the per-episode deliveries."""
    bufs = collect_eval_episodes(cfg, policy, seeds)
    pooled = {role: ([], []) for role in policy.nets}
    for b in bufs:
        for i, traj in enumerate(b.traj):
            g, v = pooled[policy.role(i)]
            g.extend(mc_returns(traj, cfg.gamma))
            v.extend(tr.value for tr in traj)
    out = {role: dict(ev=explained_variance(g, v), n=len(g), mean_G=float(np.mean(g)), mean_V=float(np.mean(v)))
           for role, (g, v) in pooled.items()}
    out["deliveries"] = [float(sum(tr.reward_raw for tr in b.traj[0])) for b in bufs]
    return out
