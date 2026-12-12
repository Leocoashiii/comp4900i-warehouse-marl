"""Own-status helpers (Report §3.1-3.2): carrying state and operational phase of one agent, read from its own raw
state, shared by the decision layer, the observation/message builder and the metrics (wrapper and heuristic alike)."""

from typing import List, Optional

from tarware.definitions import Action

from src.envs.actions import CARRIER, DELIVERED, NONE, REQUESTED, role_of
from src.envs.core import WarehouseCore

# Phases:
#   idle        not busy (deciding, or in a chosen `wait`; the wait bit is a separate observation feature)
#   travelling  busy with a non-empty path (includes a forced exit)
#   waiting     carrier: busy, path finished on a storage cell, picker not on that cell (TOGGLE_LOAD alone);
#               picker: busy and held one cell before its target (path length 1, NOOP)
#   servicing   2 steps: the step before the load/unload (busy, path finished on a storage cell, and the
#               partner role on the same cell; carrier and picker both), and the observation right after a step
#               on which this agent loaded or unloaded a shelf (carrier: carried shelf changed between none and a
#               shelf; picker: such a carrier on its cell). A delivery at a dispatch station is not servicing: a
#               carrier that has arrived at a dispatch cell, one step before the delivery, stays travelling.
# Priority: servicing > waiting > travelling > idle.

IDLE = "idle"
TRAVELLING = "travelling"
WAITING = "waiting"
SERVICING = "servicing"
PHASES = (IDLE, TRAVELLING, WAITING, SERVICING)
CARRYING = (NONE, REQUESTED, DELIVERED)


def carrying_of(core: WarehouseCore, i: int) -> str:
    """NONE / REQUESTED / DELIVERED for agent i (always NONE for the picker)."""
    shelf = core.agents[i].carrying_shelf
    if shelf is None:
        return NONE
    # Delivered shelves leave the queue and a carried shelf is never re-requested (actions.own_state).
    return REQUESTED if shelf in core.request_queue else DELIVERED


def _picker_on(core: WarehouseCore, rowcol) -> bool:
    return any(core.agent_rowcol(j) == rowcol for j in range(core.config.n_carriers, core.n_agents))


def is_waiting(core: WarehouseCore, i: int) -> bool:
    """Coordination waiting: arrived at a service cell, partner not there."""
    a = core.agents[i]
    if not a.busy:
        return False
    if role_of(core, i) == CARRIER:
        rowcol = core.agent_rowcol(i)
        on_storage = rowcol in core.storage_rowcol_set
        return a.path == [] and on_storage and not _picker_on(core, rowcol)
    # picker held one cell before its target until a carrier is there doing TOGGLE_LOAD (l. 389-394)
    return len(a.path) == 1 and a.req_action == Action.NOOP


def service_starting(core: WarehouseCore, i: int) -> bool:
    """busy, path finished on a storage cell, and an agent of the other role on the same cell.
    This is the step before the load/unload; both the carrier and the picker are 'servicing'."""
    a = core.agents[i]
    if not (a.busy and a.path == []):
        return False
    rowcol = core.agent_rowcol(i)
    if rowcol not in core.storage_rowcol_set:
        return False
    n_c = core.config.n_carriers
    partners = range(n_c, core.n_agents) if role_of(core, i) == CARRIER else range(n_c)
    return any(core.agent_rowcol(j) == rowcol for j in partners)


class PhaseTracker:
    """Computes every agent's phase after each env step (needs the previous carried shelves)."""

    def __init__(self, core: WarehouseCore):
        self.core = core
        self._prev_carried: List[Optional[int]] = []
        self.phases: List[str] = []
        self.serviced: List[bool] = []  # carriers that loaded/unloaded on the last step

    def _carried_ids(self) -> List[Optional[int]]:
        return [None if a.carrying_shelf is None else a.carrying_shelf.id for a in self.core.agents]

    def reset(self) -> List[str]:
        """Call right after core.reset(). Nobody is busy at reset, so everyone is idle."""
        self._prev_carried = self._carried_ids()
        self.serviced = [False] * self.core.n_agents
        self.phases = [self.phase_now(i, serviced=False) for i in range(self.core.n_agents)]
        return list(self.phases)

    def update(self) -> List[str]:
        """Call once after each env step (after any wrapper releases). Returns the phases."""
        core = self.core
        carried = self._carried_ids()
        n_c = core.config.n_carriers
        self.serviced = [i < n_c and (carried[i] is None) != (self._prev_carried[i] is None)
                         for i in range(core.n_agents)]
        self._prev_carried = carried
        serviced_cells = {core.agent_rowcol(i) for i in range(n_c) if self.serviced[i]}
        for j in range(n_c, core.n_agents):  # the picker serviced if a serviced carrier is on its cell
            self.serviced[j] = core.agent_rowcol(j) in serviced_cells
        self.phases = [self.phase_now(i, self.serviced[i]) for i in range(core.n_agents)]
        return list(self.phases)

    def phase_now(self, i: int, serviced: bool) -> str:
        if serviced or service_starting(self.core, i):
            return SERVICING
        if is_waiting(self.core, i):
            return WAITING
        a = self.core.agents[i]
        if not a.busy:
            return IDLE
        # busy: on its way, or arrived at a dispatch cell with the delivery counted next step
        return TRAVELLING
