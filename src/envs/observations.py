"""Observation builder and message channel (Report §3.3): the 139-dim observation of every agent and the
fixed-format broadcast message slots (committed target, carrying, phase) with one-step latency. Condition A
(messages=False) keeps the same input size with every slot marked missing and a zero payload."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.envs.actions import role_of
from src.envs.core import CoreConfig
from src.envs.decisions import COMMITTED, WAIT, DecisionEnv
from src.envs.status import CARRYING, PHASES, carrying_of

# 139-dim observation, identical layout for both roles and both conditions:
#   own id one-hot (3) | own position (2) | own target row, col, none (3)
#   | own carrying none/requested/delivered (3) | own phase idle/travelling/waiting/servicing (4)
#   | own wait active (1) | other 2 robots' positions, fixed slots by agent index (4)
#   | shelf occupancy per storage cell (48) | request flag per storage cell (48)
#   | 2 message slots: missing, target row, col, none, carrying (3), phase (4)  (2 x 11 = 22)
#   | remaining-time feature t / T (1)
# Positions are normalised by (rows - 1, cols - 1). Occupancy is 1 where a shelf is stored.
# The picker's messages always say carrying = none; its target is a storage cell or none.
# The message sent at step t = (target after the sender's step-t decision, carrying and phase as in the
# sender's o_t); it appears only in o_{t+1}. Buffers are cleared on reset, so o_0 has missing = 1 everywhere.
# Observations are returned for the agents that must decide, and for every agent on the truncation step
# (bootstrap); obs(i) works at any time.
# Information restriction: `build_obs` takes only the agent's own view (SelfView), public information
# (PublicView: positions, shelf occupancy, request flags, time) and its received message slots. Other agents'
# targets, carrying state and phase reach it only through messages (condition B).

MSG_DIM = 1 + 3 + len(CARRYING) + len(PHASES)  # 11


class ObsLayout:
    """Slices of each block in the observation vector (shared by tests and the scripted rules)."""

    def __init__(self, n_agents: int = 3, n_storage: int = 48):
        sizes = [("id", n_agents), ("pos", 2), ("target", 3), ("carrying", len(CARRYING)),
                 ("phase", len(PHASES)), ("wait", 1), ("others_pos", 2 * (n_agents - 1)),
                 ("occupied", n_storage), ("requests", n_storage),
                 ("messages", MSG_DIM * (n_agents - 1)), ("time", 1)]
        self.slices: Dict[str, slice] = {}
        start = 0
        for name, size in sizes:
            self.slices[name] = slice(start, start + size)
            start += size
        self.size = start
        self.n_agents = n_agents

    def __getitem__(self, name: str) -> slice:
        return self.slices[name]

    def message_slot(self, slot: int) -> slice:
        s = self.slices["messages"].start + slot * MSG_DIM
        return slice(s, s + MSG_DIM)


# Offsets inside one message slot
M_MISSING = 0
M_TARGET = slice(1, 4)  # row, col, none
M_CARRYING = slice(4, 4 + len(CARRYING))
M_PHASE = slice(4 + len(CARRYING), MSG_DIM)


@dataclass(frozen=True)
class SelfView:
    """What agent i knows about itself."""
    index: int
    rowcol: Tuple[int, int]
    target: Optional[Tuple[int, int]]  # committed target cell, None = no task
    carrying: str
    phase: str
    wait_active: bool


@dataclass(frozen=True)
class PublicView:
    """Information every agent sees."""
    positions: Tuple[Tuple[int, int], ...]  # every robot, by agent index
    occupied: np.ndarray  # bool per storage cell: a shelf is stored there
    requests: np.ndarray  # bool per storage cell: public request flag
    time_frac: float  # t / T


@dataclass(frozen=True)
class Message:
    """Fixed-format broadcast built from the sender's own information only."""
    target: Optional[Tuple[int, int]]
    carrying: str
    phase: str


def _norm(rowcol, grid_shape) -> Tuple[float, float]:
    return rowcol[0] / (grid_shape[0] - 1), rowcol[1] / (grid_shape[1] - 1)


def _encode_target(out: np.ndarray, rowcol, grid_shape) -> None:
    if rowcol is None:
        out[:] = (0.0, 0.0, 1.0)
    else:
        out[0], out[1] = _norm(rowcol, grid_shape)
        out[2] = 0.0


def encode_message(msg: Optional[Message], grid_shape) -> np.ndarray:
    """11-dim slot; None = missing (missing = 1, payload 0)."""
    v = np.zeros(MSG_DIM, dtype=np.float32)
    if msg is None:
        v[M_MISSING] = 1.0
        return v
    _encode_target(v[M_TARGET], msg.target, grid_shape)
    v[M_CARRYING][CARRYING.index(msg.carrying)] = 1.0
    v[M_PHASE][PHASES.index(msg.phase)] = 1.0
    return v


def build_obs(me: SelfView, public: PublicView, slots: np.ndarray, layout: ObsLayout,
              grid_shape) -> np.ndarray:
    """The 139-dim observation. `slots` are the received message slots (2 x 11) for the other agents."""
    o = np.zeros(layout.size, dtype=np.float32)
    o[layout["id"]][me.index] = 1.0
    o[layout["pos"]] = _norm(me.rowcol, grid_shape)
    _encode_target(o[layout["target"]], me.target, grid_shape)
    o[layout["carrying"]][CARRYING.index(me.carrying)] = 1.0
    o[layout["phase"]][PHASES.index(me.phase)] = 1.0
    o[layout["wait"]] = float(me.wait_active)
    others = [j for j in range(layout.n_agents) if j != me.index]
    o[layout["others_pos"]] = [x for j in others for x in _norm(public.positions[j], grid_shape)]
    o[layout["occupied"]] = public.occupied
    o[layout["requests"]] = public.requests
    o[layout["messages"]] = slots.reshape(-1)
    o[layout["time"]] = public.time_frac
    return o


class MessageEnv:
    """DecisionEnv + observations + the message channel. messages=False is condition A, True is B.

        env = MessageEnv(messages=True)
        obs, need = env.reset(seed)                       # obs: {i: (139,)} for i in need
        obs, reward, truncated, info, need = env.step({i: action for i in need})
    On the truncation step `obs` holds every agent.
    """

    def __init__(self, messages: bool, config: CoreConfig = CoreConfig(), wait_steps: int = 8):
        self.messages = bool(messages)
        self.dec = DecisionEnv(config, wait_steps)
        self.core = self.dec.core
        self.amap = self.dec.amap
        self.n_agents = self.dec.n_agents
        self.n_carriers = self.dec.n_carriers
        self.layout = ObsLayout(self.n_agents, self.core.n_storage)
        self.grid_shape = self.core.grid_shape
        self._missing = encode_message(None, self.grid_shape)
        self.inbox: List[Optional[Message]] = []  # last message from each sender (None = missing)

    @property
    def obs_size(self) -> int:
        return self.layout.size

    # ------------------------------------------------------------------ API
    def reset(self, seed: int):
        need = self.dec.reset(seed)
        self.inbox = [None] * self.n_agents  # buffers cleared on reset
        return {i: self.obs(i) for i in need}, need

    def mask(self, i: int) -> np.ndarray:
        return self.dec.mask(i)

    def step(self, decisions: Dict[int, int]):
        # o_t self-status of every sender, before the env advances
        pre = [(carrying_of(self.core, i), self.dec.phases[i]) for i in range(self.n_agents)]
        reward, truncated, info, need = self.dec.step(decisions)
        if self.messages:
            self.inbox = [Message(self._target_cell(i, self.dec.sent_targets[i]), *pre[i])
                          for i in range(self.n_agents)]
        who = range(self.n_agents) if truncated else need
        return {i: self.obs(i) for i in who}, reward, truncated, info, need

    def obs(self, i: int) -> np.ndarray:
        return build_obs(self.self_view(i), self.public_view(), self.received(i), self.layout,
                         self.grid_shape)

    def obs_without_messages(self, i: int) -> np.ndarray:
        """E1 critic input: obs(i) with every message slot missing = 1 and zero payload, i.e. exactly
        what condition A's obs(i) is in the same state. Training-only critic input; never given to an actor."""
        slots = np.stack([self._missing] * (self.n_agents - 1))
        return build_obs(self.self_view(i), self.public_view(), slots, self.layout, self.grid_shape)

    # --------------------------------------------------------- the inputs
    def self_view(self, i: int) -> SelfView:
        c = self.dec.ctl[i]
        target = c.target if (c.mode == COMMITTED or c.w_check) else None  # forced exit -> none
        return SelfView(index=i, rowcol=self.core.agent_rowcol(i), target=self._target_cell(i, target),
                        carrying=carrying_of(self.core, i), phase=self.dec.phases[i],
                        wait_active=c.mode == WAIT)

    def public_view(self) -> PublicView:
        core = self.core
        return PublicView(positions=tuple(core.agent_rowcol(j) for j in range(self.n_agents)),
                          occupied=~core.empty_flags(), requests=core.request_flags(),
                          time_frac=core.t / core.config.horizon)

    def received(self, i: int) -> np.ndarray:
        """Message slots of agent i: one per other agent, in agent-index order."""
        others = [j for j in range(self.n_agents) if j != i]
        if not self.messages:
            return np.stack([self._missing] * len(others))
        return np.stack([encode_message(self.inbox[j], self.grid_shape) for j in others])

    def _target_cell(self, i: int, index: Optional[int]) -> Optional[Tuple[int, int]]:
        if index is None:
            return None
        return self.amap.index_to_rowcol[role_of(self.core, i)][index]
