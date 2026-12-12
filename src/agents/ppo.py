# Adapted from marl-book/codebase @ 23a5ed238ac2e29131f84c36b2ce9098945211db
#   - the PPO clipped surrogate, entropy bonus and value loss of PPONetwork.update in marlbase/ac/model.py
# Our changes:
#   - advantages and returns come from macro-action GAE with gamma^tau (src/agents/macro.py), computed
#     once before the update with the rollout critic, instead of n-step returns from a target critic;
#   - old log-probs are the ones stored at rollout time (same parameters; a test checks ratio == 1);
#   - shuffled minibatches per role and epoch, advantages normalised per role over the update batch,
#     gradient-norm clipping, per-role mean losses (one optimizer per role);
#   - extra diagnostics: approximate KL and clip fraction;
#   - MAPPO: the critic may take a separate input (`RoleBatch.critic_obs`, the global state).
"""PPO clipped-surrogate update for one role network, on decision-level (macro-action) samples (Report §3.4)."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch

from src.agents.networks import RoleActorCritic


@dataclass
class RoleBatch:
    obs: torch.Tensor  # (N, obs_dim)
    mask: torch.Tensor  # (N, A) bool
    action: torch.Tensor  # (N,) long
    logp: torch.Tensor  # (N,) log-prob at rollout time
    adv: torch.Tensor  # (N,) GAE advantage (not normalised)
    ret: torch.Tensor  # (N,) GAE return = adv + V_old
    critic_obs: Optional[torch.Tensor] = None  # MAPPO critic input; None = the critic sees obs (IPPO)

    def __len__(self):
        return self.obs.shape[0]


def ppo_update(net: RoleActorCritic, optimizer: torch.optim.Optimizer, batch: RoleBatch, *,
               epochs: int, minibatches: int, clip: float, entropy_coef: float, value_coef: float,
               max_grad_norm: float, generator: torch.Generator) -> Dict[str, float]:
    n = len(batch)
    if n == 0:
        return {}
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
            # masked entries: prob 0 -> contribute 0 (avoid 0 * -1e8 rounding issues explicitly)
            entropy = -(torch.where(batch.mask[idx], probs * logp_all, torch.zeros_like(probs))).sum(-1)
            values = net.value(batch.obs[idx] if batch.critic_obs is None else batch.critic_obs[idx])

            ratio = torch.exp(logp - batch.logp[idx])
            a = adv[idx]
            surr1 = ratio * a
            surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * a
            actor_loss = -torch.min(surr1, surr2).mean() - entropy_coef * entropy.mean()
            value_loss = (batch.ret[idx] - values).pow(2).mean()
            loss = actor_loss + value_coef * value_loss

            optimizer.zero_grad()
            loss.backward()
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
                metrics["ratio_first"].append(ratio.mean().item())
    out = {k: float(np.mean(v)) for k, v in metrics.items() if k != "ratio_first"}
    out["ratio_first"] = metrics["ratio_first"][0]
    out["samples"] = n
    return out
