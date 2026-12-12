"""Decision-level (macro-action) transitions and GAE with gamma^tau over the duration tau of each decision
(Report §3.4). At the horizon T every open transition is closed with tau = T - t_k and bootstrapped with V(o_T)."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

# Timing: a decision made when the env is at step t is applied in the env step t -> t+1, whose team reward is
# r_t. An agent that decides at t_k and next at t_{k+1} gets
#     tau_k = t_{k+1} - t_k,   R_k = sum_{j=0}^{tau_k-1} gamma^j r_{t_k+j}.
# Every agent decides at reset (t = 0) and every decision closes the previous one, so each agent always has
# exactly one open transition and its taus tile [0, T].


@dataclass
class Transition:
    obs: np.ndarray
    mask: np.ndarray
    action: int
    logp: float
    value: float  # V(o_{t_k}) at rollout time
    t: int  # decision step t_k
    reward: float = 0.0  # R_k (discounted within the macro-action)
    reward_raw: float = 0.0  # undiscounted sum (checks only)
    tau: Optional[int] = None
    next_value: Optional[float] = None  # V(o_{t_{k+1}}), or V(o_T) when truncated
    truncated: bool = False  # closed at T (bootstrap)
    critic_obs: Optional[np.ndarray] = None  # MAPPO critic input (global state); None = IPPO (critic sees obs)


@dataclass
class EpisodeBuffer:
    """Per-agent macro transitions of one episode."""
    n_agents: int
    gamma: float
    traj: List[List[Transition]] = field(default_factory=list)

    def __post_init__(self):
        self.traj = [[] for _ in range(self.n_agents)]
        self._open: List[Optional[Transition]] = [None] * self.n_agents

    def has_open(self, i: int) -> bool:
        return self._open[i] is not None

    def decide(self, i: int, t: int, obs, mask, action: int, logp: float, value: float,
               critic_obs=None) -> None:
        """Agent i decides at step t: close its open transition (next value = this value), open a new one.
        `critic_obs` (MAPPO only) is the critic's input at this decision; `value` must be V(critic_obs)."""
        prev = self._open[i]
        if prev is not None:
            self._close(prev, t, value, truncated=False)
        tr = Transition(obs=np.asarray(obs, dtype=np.float32), mask=np.asarray(mask, dtype=bool),
                        action=int(action), logp=float(logp), value=float(value), t=int(t),
                        critic_obs=None if critic_obs is None else np.asarray(critic_obs, dtype=np.float32))
        self.traj[i].append(tr)
        self._open[i] = tr

    def add_reward(self, t: int, r: float) -> None:
        """Team reward r_t of env step t -> t+1, added to every open transition."""
        for tr in self._open:
            if tr is not None:
                if t < tr.t:
                    raise ValueError(f"reward of step {t} before decision step {tr.t}")
                tr.reward += self.gamma ** (t - tr.t) * r
                tr.reward_raw += r

    def truncate(self, T: int, values_T: Dict[int, float]) -> None:
        """close every open transition at the horizon with bootstrap value V(o_T)."""
        for i, tr in enumerate(self._open):
            if tr is not None:
                self._close(tr, T, values_T[i], truncated=True)
            self._open[i] = None

    def _close(self, tr: Transition, t_next: int, next_value: float, truncated: bool) -> None:
        tau = t_next - tr.t
        if tau < 1:
            raise ValueError(f"macro-action of length {tau} (decided at {tr.t}, closed at {t_next})")
        tr.tau, tr.next_value, tr.truncated = tau, float(next_value), truncated


def gae(rewards, values, next_values, taus, gamma: float, lam: float):
    """GAE over one agent's macro transitions of one episode (in time order).

        delta_k = R_k + gamma^tau_k V(o_{k+1}) - V(o_k)
        A_k     = delta_k + gamma^tau_k * lam * A_{k+1}      (lam once per decision)
    The last transition's next value is the bootstrap V(o_T); nothing crosses the episode end.
    Returns (advantages, returns = advantages + values).
    """
    rewards, values = np.asarray(rewards, float), np.asarray(values, float)
    next_values, taus = np.asarray(next_values, float), np.asarray(taus, float)
    disc = gamma ** taus
    adv = np.zeros_like(rewards)
    running = 0.0
    for k in reversed(range(len(rewards))):
        delta = rewards[k] + disc[k] * next_values[k] - values[k]
        running = delta + disc[k] * lam * running
        adv[k] = running
    return adv, adv + values


def episode_advantages(buf: EpisodeBuffer, gamma: float, lam: float):
    """GAE for every agent of a finished episode. Returns a list (per agent) of (adv, ret) arrays."""
    out = []
    for i, traj in enumerate(buf.traj):
        if any(tr.tau is None for tr in traj):
            raise ValueError(f"agent {i} has an open transition; call truncate() first")
        if traj:
            # consecutive transitions chain: next_value of k is value of k+1
            for a, b in zip(traj, traj[1:]):
                assert a.t + a.tau == b.t and a.next_value == b.value
            assert traj[-1].truncated
        out.append(gae([tr.reward for tr in traj], [tr.value for tr in traj],
                       [tr.next_value for tr in traj], [tr.tau for tr in traj], gamma, lam))
    return out
