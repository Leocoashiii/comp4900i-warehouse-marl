"""Action mapping and role masks (Report §3.1-3.2): our per-role action indices <-> TA-RWARE action ids plus an
appended `wait` index, and masks built only from the agent's own state and public information (request flags,
shelf occupancy), with the forced exit to the nearest parking cell when a carrier has no valid action."""

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

import numpy as np

from src.envs.core import WarehouseCore

CARRIER = "carrier"
PICKER = "picker"

NONE = "none"
REQUESTED = "requested"
DELIVERED = "delivered"


class ActionMap:
    """Maps our per-role action indices to TA-RWARE action ids (wait -> 0).

    Carrier (55): 0..47 storage (env 7..54), 48..53 dispatch (env 1..6), 54 wait.
    Picker (49): 0..47 storage (env 7..54), 48 wait.
    """

    def __init__(self, core: WarehouseCore):
        self.n_storage = core.n_storage
        self.n_dispatch = core.n_dispatch
        # env id of each non-wait index, per role
        self._targets: Dict[str, List[int]] = {
            CARRIER: list(core.storage_ids) + list(core.dispatch_ids),
            PICKER: list(core.storage_ids),
        }
        self._rowcol_to_index: Dict[str, Dict[Tuple[int, int], int]] = {
            role: {core.id_to_rowcol[env_id]: k for k, env_id in enumerate(ids)}
            for role, ids in self._targets.items()
        }
        self.index_to_rowcol: Dict[str, List[Tuple[int, int]]] = {
            role: [core.id_to_rowcol[env_id] for env_id in ids] for role, ids in self._targets.items()
        }

    def n_actions(self, role: str) -> int:
        return len(self._targets[role]) + 1

    def wait(self, role: str) -> int:
        return len(self._targets[role])

    def dispatch_slice(self) -> slice:
        """Carrier indices of the dispatch stations."""
        return slice(self.n_storage, self.n_storage + self.n_dispatch)

    def to_env(self, role: str, index: int) -> int:
        if not 0 <= index < self.n_actions(role):
            raise ValueError(f"{role} action index {index} outside 0..{self.n_actions(role) - 1}")
        if index == self.wait(role):
            return 0
        return self._targets[role][index]

    def from_env(self, role: str, env_id: int) -> int:
        if env_id == 0:
            return self.wait(role)
        return self._targets[role].index(env_id)

    def index_of_cell(self, role: str, rowcol: Tuple[int, int]) -> Optional[int]:
        """Our action index of a cell, or None if the cell is not a target for this role."""
        return self._rowcol_to_index[role].get(tuple(rowcol))


@dataclass(frozen=True)
class OwnState:
    """What an agent knows about itself."""
    role: str
    rowcol: Tuple[int, int]
    carrying: str  # NONE / REQUESTED / DELIVERED (always NONE for the picker)
    on_parking: bool  # highway cell that is not a dispatch cell
    lost: FrozenSet[int] = frozenset()  # storage indices whose claim this carrier lost


@dataclass(frozen=True)
class PublicInfo:
    """Information every agent sees (length n_storage, in storage index order)."""
    request_flags: np.ndarray  # bool: stored shelf is requested
    empty_flags: np.ndarray  # bool: no shelf stored


@dataclass(frozen=True)
class MaskResult:
    mask: np.ndarray  # bool, length n_actions(role)
    forced_exit: bool  # True: no valid action; send the carrier to the nearest parking cell


def role_of(core: WarehouseCore, i: int) -> str:
    return CARRIER if i < core.config.n_carriers else PICKER


def own_state(core: WarehouseCore, i: int, lost: Iterable[int] = ()) -> OwnState:
    a = core.agents[i]
    role = role_of(core, i)
    if a.carrying_shelf is None:
        carrying = NONE
    elif a.carrying_shelf in core.request_queue:
        carrying = REQUESTED
    else:
        # Delivered shelves leave the queue and a carried shelf is never re-requested
        # (process_shelf_deliveries excludes carried shelves), so this means "delivered".
        carrying = DELIVERED
    rowcol = core.agent_rowcol(i)
    return OwnState(role=role, rowcol=rowcol, carrying=carrying, on_parking=core.is_parking(rowcol),
                    lost=frozenset(int(k) for k in lost))


def public_info(core: WarehouseCore) -> PublicInfo:
    return PublicInfo(request_flags=core.request_flags(), empty_flags=core.empty_flags())


def compute_mask(own: OwnState, public: PublicInfo, amap: ActionMap) -> MaskResult:
    """Role mask from the agent's own state and public information only.

    Picker: active request cells + empty storage cells + wait. Empty carrier: active request cells + wait (wait only
    on a parking cell; storage cells whose claim it lost are masked). Carrier holding a requested shelf: the dispatch
    stations; holding a delivered shelf: empty storage cells (never wait). The agent's own cell is always masked.
    """
    ns = amap.n_storage
    mask = np.zeros(amap.n_actions(own.role), dtype=bool)
    if own.role == PICKER:
        mask[:ns] = public.request_flags | public.empty_flags
        mask[amap.wait(PICKER)] = True  # the picker may always wait
    elif own.carrying == NONE:
        mask[:ns] = public.request_flags
        mask[list(own.lost)] = False  # requests whose claim this carrier lost
        mask[amap.wait(CARRIER)] = own.on_parking  # wait only on a parking cell
    elif own.carrying == REQUESTED:
        mask[amap.dispatch_slice()] = True  # holding a requested shelf: deliver
    elif own.carrying == DELIVERED:
        mask[:ns] = public.empty_flags  # holding a delivered shelf: return it
    else:
        raise ValueError(f"unknown carrying state {own.carrying!r}")

    own_index = amap.index_of_cell(own.role, own.rowcol)
    if own_index is not None:
        mask[own_index] = False  # own cell (empty path)

    if mask.any():
        return MaskResult(mask, forced_exit=False)
    # Forced exit: only a carrier off a parking cell can end up here (pickers always have wait,
    # carriers on a parking cell have wait unless they hold a shelf, and a held requested shelf
    # always has dispatch stations). Never hand out an all-zero mask.
    assert own.role == CARRIER and not own.on_parking, f"empty mask for {own}"
    return MaskResult(mask, forced_exit=True)


def agent_mask(core: WarehouseCore, amap: ActionMap, i: int, lost: Iterable[int] = ()) -> MaskResult:
    return compute_mask(own_state(core, i, lost), public_info(core), amap)


def nearest_parking_cell(core: WarehouseCore, i: int) -> Tuple[int, int]:
    """Nearest parking cell (highway, not dispatch) by path length (= Manhattan distance for carriers),
    skipping cells where another agent stands (positions are public). Ties: lowest (row, col)."""
    r0, c0 = core.agent_rowcol(i)
    others = {core.agent_rowcol(j) for j in range(core.n_agents) if j != i}
    candidates = [rc for rc in core.parking_cells if rc not in others]
    return min(candidates, key=lambda rc: (abs(rc[0] - r0) + abs(rc[1] - c0), rc))


def forced_exit(core: WarehouseCore, i: int) -> Tuple[int, int]:
    """Forced exit: send carrier i to the nearest parking cell. Returns the cell.

    An empty carrier is freed by the env on arrival; a carrier holding a shelf is not, so the
    decision layer releases it when its path is empty.
    """
    assert role_of(core, i) == CARRIER, "forced exit is for carriers only"
    cell = nearest_parking_cell(core, i)
    core.send_to_cell(i, cell)
    return cell
