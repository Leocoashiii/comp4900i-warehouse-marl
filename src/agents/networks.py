# Adapted from marl-book/codebase @ 23a5ed238ac2e29131f84c36b2ce9098945211db
#   - orthogonal_init, FCNetwork: marlbase/utils/models.py
#   - masked_logits: the masking rule of A2CNetwork.get_dist in marlbase/ac/model.py
# Our changes (marked "OURS" below): FCNetwork.forward returns only the output (no RNN hidden state);
# orthogonal_init takes a gain and FCNetwork an optional output-layer gain (default = book sqrt(2));
# RoleActorCritic / IPPOPolicy (role-based parameter sharing for our 2 carriers + 1 picker),
# sampling with an explicit torch.Generator and greedy evaluation.
"""Actor-critic networks (Report §3.4): carriers 0 and 1 share one actor and one critic (55 actions), the picker has
its own (49 actions); masked logits; every input is the agent's own 139-dim observation (decentralized critic)."""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

CARRIER = "carrier"
PICKER = "picker"


DEFAULT_GAIN = float(np.sqrt(2))  # book default, every layer


def orthogonal_init(m, gain: float = DEFAULT_GAIN):  # OURS: gain argument (book: fixed sqrt(2))
    nn.init.orthogonal_(m.weight.data, gain=gain)
    nn.init.constant_(m.bias.data, 0)
    return m


class FCNetwork(nn.Module):
    def __init__(self, dims, activation=nn.ReLU, final_activation=None, use_orthogonal_init=True,
                 out_gain: Optional[float] = None):
        """
        Create fully-connected network
        :param dims: list of dimensions for the network
        :param activation: activation function to use
        :param final_activation: activation function to use on output (if any)
        :param use_orthogonal_init: whether to use orthogonal initialization
        :param out_gain: OURS: orthogonal gain of the last layer only (None = book default sqrt(2)).
            orthogonal_ draws the same random matrix whatever the gain, so the RNG stream and every other
            layer are unchanged; the last layer's weights are only rescaled.
        :return: sequential network
        """
        super().__init__()
        mods = []

        input_size = dims[0]
        h_sizes = dims[1:]

        init_fn = orthogonal_init if use_orthogonal_init else lambda x, gain=None: x
        n_layers = len(h_sizes)

        def gain_of(layer: int) -> float:  # OURS
            return out_gain if (out_gain is not None and layer == n_layers - 1) else DEFAULT_GAIN

        mods = [init_fn(nn.Linear(input_size, h_sizes[0]), gain=gain_of(0))]
        for i in range(len(h_sizes) - 1):
            mods.append(activation())
            mods.append(init_fn(nn.Linear(h_sizes[i], h_sizes[i + 1]), gain=gain_of(i + 1)))

        if final_activation:
            mods.append(final_activation())

        self.network = nn.Sequential(*mods)

    def forward(self, x):  # OURS: no hidden state
        return self.network(x)


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Book rule: invalid actions get logit -1e8, so their probability is exactly 0 in float32."""
    mask = mask.to(logits.dtype)
    return logits * mask + (1 - mask) * -1e8


# ----------------------------------------------------------------------------------- OURS
class RoleActorCritic(nn.Module):
    """Separate actor and critic for one role."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: Sequence[int] = (128, 128),
                 actor_out_gain: float = DEFAULT_GAIN):
        super().__init__()
        self.n_actions = n_actions
        # actor_out_gain changes only the actor's output layer; the critic keeps the book init
        self.actor = FCNetwork([obs_dim, *hidden, n_actions], out_gain=actor_out_gain)
        self.critic = FCNetwork([obs_dim, *hidden, 1])

    def dist_logits(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Log-probabilities (log_softmax of the masked logits)."""
        return torch.log_softmax(masked_logits(self.actor(obs), mask), dim=-1)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


class IPPOPolicy(nn.Module):
    """One RoleActorCritic per role; agents 0..n_carriers-1 are carriers, the rest pickers."""

    def __init__(self, obs_dim: int, n_actions: Dict[str, int], n_carriers: int,
                 hidden: Sequence[int] = (128, 128), actor_out_gain: float = DEFAULT_GAIN):
        super().__init__()
        self.n_carriers = n_carriers
        self.nets = nn.ModuleDict({role: RoleActorCritic(obs_dim, n, hidden, actor_out_gain)
                                   for role, n in n_actions.items()})

    def role(self, i: int) -> str:
        return CARRIER if i < self.n_carriers else PICKER

    def net(self, i: int) -> RoleActorCritic:
        return self.nets[self.role(i)]

    @torch.no_grad()
    def act(self, i: int, obs: np.ndarray, mask: np.ndarray, generator: torch.Generator,
            greedy: bool = False) -> Tuple[int, float, float]:
        """Sample (or argmax) a valid action. Returns (action, log-prob, value)."""
        net = self.net(i)
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        m = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
        logp = net.dist_logits(o, m)[0]
        if greedy:
            a = int(torch.argmax(logp))
        else:
            a = int(torch.multinomial(logp.exp(), 1, generator=generator))
        if not mask[a]:  # cannot happen: masked actions have probability 0
            raise AssertionError(f"agent {i}: sampled masked action {a}")
        return a, float(logp[a]), float(net.value(o)[0])

    @torch.no_grad()
    def value(self, i: int, obs: np.ndarray) -> float:
        return float(self.net(i).value(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0])
