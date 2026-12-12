"""Core environment layer: builds the TA-RWARE tiny warehouse (2 carriers, 1 picker, R requests, horizon T),
replaces the env reward with the shared team reward (requested shelves delivered per step) and reports the time
limit as truncation (Report §3.1-3.2). TA-RWARE seeds the global numpy/`random` RNGs in reset() and draws requests
from the global numpy RNG, so other code must use its own np.random.Generator."""

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from tarware.definitions import AgentType, CollisionLayers
from tarware.warehouse import RewardType, Warehouse

# Tiny layout parameters (see external/.../tarware/__init__.py, _sizes["tiny"]).
_TINY = dict(shelf_columns=3, shelf_rows=1, column_height=8)


@dataclass(frozen=True)
class CoreConfig:
    n_carriers: int = 2
    n_pickers: int = 1
    n_requests: int = 2  # R
    horizon: int = 500  # T


class WarehouseCore:
    """Thin wrapper around tarware.warehouse.Warehouse with a team reward and fixed horizon."""

    def __init__(self, config: CoreConfig = CoreConfig()):
        self.config = config
        self.raw = Warehouse(
            **_TINY,
            num_agvs=config.n_carriers,
            num_pickers=config.n_pickers,
            request_queue_size=config.n_requests,
            max_inactivity_steps=None,
            max_steps=config.horizon,
            reward_type=RewardType.INDIVIDUAL,  # ignored: we replace the rewards
            observation_type="partial",  # ignored: we build our own observations later
        )
        self.n_agents = config.n_carriers + config.n_pickers

        # Static layout. Map values in TA-RWARE are (row, col); env.goals is (col, row).
        coords = self.raw.action_id_to_coords_map
        self.n_dispatch = len(self.raw.goals)
        self.dispatch_ids: List[int] = list(range(1, self.n_dispatch + 1))
        self.storage_ids: List[int] = list(range(self.n_dispatch + 1, len(coords) + 1))
        self.n_storage = len(self.storage_ids)
        self.id_to_rowcol: Dict[int, Tuple[int, int]] = dict(coords)
        self.rowcol_to_id: Dict[Tuple[int, int], int] = {v: k for k, v in coords.items()}
        self.grid_shape: Tuple[int, int] = tuple(self.raw.grid_size)

        # Storage cells in action-id order: index k <-> env id storage_ids[k] (= k + n_dispatch + 1).
        self.storage_rowcols: List[Tuple[int, int]] = [self.id_to_rowcol[i] for i in self.storage_ids]
        self.storage_rowcol_set = frozenset(self.storage_rowcols)
        self._storage_rows = np.array([r for r, _ in self.storage_rowcols])
        self._storage_cols = np.array([c for _, c in self.storage_rowcols])
        # Highway (aisle) cells; storage and dispatch cells are not highway. Fixed by the layout.
        self.highway = np.asarray(self.raw.highways, dtype=bool)
        self.highway_cells: List[Tuple[int, int]] = [
            (int(r), int(c)) for r, c in zip(*np.nonzero(self.highway))
        ]
        # TA-RWARE marks the dispatch cells as highway too. Parking cells = highway minus dispatch cells.
        # Only our masks (carrier `wait`) and the forced exit
        # use them; raw.highways is left untouched, so movement and the env's own logic do not change.
        self.dispatch_rowcols: List[Tuple[int, int]] = [self.id_to_rowcol[i] for i in self.dispatch_ids]
        self.parking = self.highway.copy()
        for rc in self.dispatch_rowcols:
            self.parking[rc] = False
        self.parking_cells: List[Tuple[int, int]] = [
            (int(r), int(c)) for r, c in zip(*np.nonzero(self.parking))
        ]

        self.t = 0
        self._done = True

    # ------------------------------------------------------------------ API
    def reset(self, seed: int) -> Dict:
        """Start a new episode. `seed` is required so every episode is reproducible."""
        if seed is None:
            raise ValueError("WarehouseCore.reset needs an explicit integer seed")
        self.raw.reset(seed=int(seed))
        self.t = 0
        self._done = False
        self._check_roles()
        return {"t": 0}

    def step(self, env_actions: Sequence[int]) -> Tuple[int, bool, bool, Dict]:
        """Advance one simulator step with raw TA-RWARE action ids (one per agent).

        Returns (team_reward, terminated, truncated, info).
        team_reward = number of requested shelves first delivered at this step.
        terminated is always False (the task has no terminal state);
        truncated is True on the step that reaches the horizon T.
        """
        if self._done:
            raise RuntimeError("step() called on a finished episode; call reset(seed) first")
        if len(env_actions) != self.n_agents:
            raise ValueError(f"expected {self.n_agents} actions, got {len(env_actions)}")
        actions = [int(a) for a in env_actions]
        for a in actions:
            if not 0 <= a < self.raw.action_size:
                raise ValueError(f"action id {a} outside 0..{self.raw.action_size - 1}")

        _, _env_rewards, env_term, env_trunc, info = self.raw.step(actions)
        self.t += 1

        team_reward = int(info["shelf_deliveries"])
        truncated = self.t >= self.config.horizon
        # The raw env ends at exactly the same step (max_steps = horizon, no inactivity limit).
        assert all(env_term) == truncated and all(env_trunc) == truncated, "horizon mismatch"
        self._done = truncated

        info = dict(info)
        info["t"] = self.t
        return team_reward, False, truncated, info

    # ------------------------------------------------------------- helpers
    @property
    def agents(self):
        """Raw TA-RWARE agent objects, carriers first then pickers (index = agent index)."""
        return self.raw.agents

    @property
    def request_queue(self):
        return self.raw.request_queue

    def agent_rowcol(self, i: int) -> Tuple[int, int]:
        a = self.raw.agents[i]
        return int(a.y), int(a.x)

    def is_highway(self, rowcol: Tuple[int, int]) -> bool:
        """TA-RWARE highway cell (includes the dispatch cells)."""
        return bool(self.highway[rowcol])

    def is_parking(self, rowcol: Tuple[int, int]) -> bool:
        """A cell where a carrier may `wait` and where a forced exit may end (highway, not dispatch)."""
        return bool(self.parking[rowcol])

    # ---------------------------------------------- public information
    # Both vectors use the stored-shelf layer only: a shelf on a carrier is not "stored" anywhere.
    def stored_shelf_ids(self) -> np.ndarray:
        """Id of the shelf stored at each storage cell (0 = empty), length n_storage."""
        return self.raw.grid[CollisionLayers.SHELVES, self._storage_rows, self._storage_cols].astype(int)

    def request_flags(self) -> np.ndarray:
        """Public request flags: True where the stored shelf is in the request queue (length n_storage).

        A requested shelf that has been lifted is no longer flagged.
        """
        stored = self.stored_shelf_ids()
        requested = [s.id for s in self.raw.request_queue]
        return (stored > 0) & np.isin(stored, requested)

    def empty_flags(self) -> np.ndarray:
        """Public shelf occupancy: True where no shelf is stored (length n_storage).

        The number of empty cells always equals the number of shelves being carried.
        """
        return self.stored_shelf_ids() == 0

    # ------------------------------------------- wrapper state control
    # TA-RWARE ignores actions while an agent is busy, and a carrier waiting for the picker is never
    # released by the env. The wrapper therefore changes agent state directly.
    def release(self, i: int) -> None:
        """Cancel agent i's current task; it is free to take a new target on the next step."""
        a = self.raw.agents[i]
        a.busy = False
        a.path = []
        a.target = 0

    def send_to_cell(self, i: int, rowcol: Tuple[int, int]) -> int:
        """Send agent i to any cell, including highway cells that have no action id (forced exit).

        Sets the path the same way the env does for a normal target (l. 366-370), with target = 0.
        Returns the path length. A carrier holding a shelf is NOT freed by the env on arrival at a
        highway cell; the caller must release it.
        """
        a = self.raw.agents[i]
        self.release(i)
        path = self.raw.find_path((a.y, a.x), rowcol, a, care_for_agents=False)
        assert path, f"no path from {(a.y, a.x)} to {rowcol}"
        a.path = path
        a.busy = True
        self.raw.stuck_counters[a.id - 1].reset((a.x, a.y))
        return len(path)

    def _check_roles(self) -> None:
        types = [a.type for a in self.raw.agents]
        expected = [AgentType.AGV] * self.config.n_carriers + [AgentType.PICKER] * self.config.n_pickers
        assert types == expected, f"unexpected agent order {types}"
