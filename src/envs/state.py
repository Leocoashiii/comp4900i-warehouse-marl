"""Global state for the centralized MAPPO critic (Report §3.4), used only in training: the union of every agent's
own view and the public information (139 dims for 3 agents), with no message slot, so the critic input is the same
function of the env state in conditions A and B."""

from typing import Dict

import numpy as np

from src.envs.observations import MessageEnv, ObsLayout, PublicView, SelfView, _encode_target, _norm
from src.envs.status import CARRYING, PHASES

#     state = build_state(env, i)        # env: MessageEnv (condition A or B), i: agent being evaluated
# Layout: own-id one-hot of agent i (n_agents)
#   | for every agent j in fixed index order: position (2), target row/col/none (3), carrying (3), phase (4),
#     wait active (1)                                                            (13 per agent)
#   | shelf occupancy per storage cell (48) | request flag per storage cell (48) | t / T (1)
# Encoded with the observation's own encoders.

AGENT_FIELDS = (("pos", 2), ("target", 3), ("carrying", len(CARRYING)), ("phase", len(PHASES)), ("wait", 1))
AGENT_DIM = sum(size for _, size in AGENT_FIELDS)  # 13


class StateLayout:
    """Slices of each block of the global state."""

    def __init__(self, n_agents: int = 3, n_storage: int = 48):
        sizes = [("id", n_agents), ("agents", AGENT_DIM * n_agents), ("occupied", n_storage),
                 ("requests", n_storage), ("time", 1)]
        self.slices: Dict[str, slice] = {}
        start = 0
        for name, size in sizes:
            self.slices[name] = slice(start, start + size)
            start += size
        self.size = start
        self.n_agents = n_agents

    def __getitem__(self, name: str) -> slice:
        return self.slices[name]

    def agent_field(self, j: int, field: str) -> slice:
        """Slice of one field of agent j's block."""
        s = self.slices["agents"].start + j * AGENT_DIM
        for name, size in AGENT_FIELDS:
            if name == field:
                return slice(s, s + size)
            s += size
        raise KeyError(field)


def encode_state(i: int, views, public: PublicView, layout: StateLayout, grid_shape) -> np.ndarray:
    """Global state for agent i from every agent's SelfView (in index order) and the public view."""
    s = np.zeros(layout.size, dtype=np.float32)
    s[layout["id"]][i] = 1.0
    for j, me in enumerate(views):
        assert me.index == j
        s[layout.agent_field(j, "pos")] = _norm(me.rowcol, grid_shape)
        _encode_target(s[layout.agent_field(j, "target")], me.target, grid_shape)
        s[layout.agent_field(j, "carrying")][CARRYING.index(me.carrying)] = 1.0
        s[layout.agent_field(j, "phase")][PHASES.index(me.phase)] = 1.0
        s[layout.agent_field(j, "wait")] = float(me.wait_active)
    s[layout["occupied"]] = public.occupied
    s[layout["requests"]] = public.requests
    s[layout["time"]] = public.time_frac
    return s


def state_layout(env: MessageEnv) -> StateLayout:
    return StateLayout(env.n_agents, env.core.n_storage)


def build_state(env: MessageEnv, i: int, layout: StateLayout = None) -> np.ndarray:
    """MAPPO critic input of agent i at the env's current step (reads no message buffer)."""
    layout = layout or state_layout(env)
    views = [env.self_view(j) for j in range(env.n_agents)]
    return encode_state(i, views, env.public_view(), layout, env.grid_shape)


def obs_without_messages(obs: np.ndarray, layout: ObsLayout) -> np.ndarray:
    """An observation with its message block removed (for tests: the state holds the same information)."""
    keep = np.ones(layout.size, dtype=bool)
    keep[layout["messages"]] = False
    return obs[keep]
