"""Matched-information scripted reference policies, scripted-A (no messages) and scripted-B (messages)
(Report §3.4, references). A policy sees only the 139-dim observation, the action mask and the static map tables,
never the env, so it cannot read hidden state."""

from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np
from tarware.heuristic import flatten_list, split_list

from src.envs.actions import CARRIER, DELIVERED, NONE, PICKER, REQUESTED
from src.envs.observations import M_CARRYING, M_MISSING, M_PHASE, M_TARGET, ObsLayout
from src.envs.status import CARRYING, PHASES, TRAVELLING, WAITING

# Carrier:
#   holding nothing        nearest visible request; with messages, skip requests announced as targets by the
#                          other carrier's message ("claimed"), and if all are claimed: wait if allowed, else the
#                          nearest one anyway. No request available: wait.
#   holding requested      nearest dispatch station.
#   holding delivered      nearest empty storage cell (same rule in A and B).
#   At a W-step check, an arrived carrier keeps waiting (its own cell is its target, distance 0).
# Picker:
#   no messages            the candidate (request or empty storage cell) in the picker's zone closest to any
#                          carrier; no candidate in the zone: wait.
#   with messages          the storage cell announced by the carrier nearest to the picker whose message phase
#                          is travelling or waiting and whose cell is in the picker's zone; if none is valid, the
#                          no-message rule.
#   If the best cell is the picker's own cell (masked), it waits there instead.
#   Zones: the storage cells split among the pickers exactly as the TA-RWARE heuristic does
#   (`split_list(raw.rack_groups, n_pickers)`). With one picker the zone is every storage cell.
# Distances are Manhattan (carrier path length). Ties: lower action index.

Cell = Tuple[int, int]


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class ObsReader:
    """Decodes an observation vector (static layout only)."""

    def __init__(self, layout: ObsLayout, grid_shape: Tuple[int, int], n_carriers: int):
        self.L = layout
        self.rows, self.cols = grid_shape[0] - 1, grid_shape[1] - 1
        self.n_carriers = n_carriers

    def cell(self, rc) -> Cell:
        return int(round(rc[0] * self.rows)), int(round(rc[1] * self.cols))

    def target(self, v) -> Optional[Cell]:
        return None if v[2] == 1.0 else self.cell(v[:2])

    def read(self, o: np.ndarray) -> Dict:
        L = self.L
        me = int(np.argmax(o[L["id"]]))
        others = [j for j in range(L.n_agents) if j != me]
        pos = o[L["others_pos"]].reshape(-1, 2)
        positions = {me: self.cell(o[L["pos"]])}
        msgs = {}
        for slot, j in enumerate(others):
            positions[j] = self.cell(pos[slot])
            m = o[L.message_slot(slot)]
            msgs[j] = None if m[M_MISSING] == 1.0 else dict(
                target=self.target(m[M_TARGET]),
                carrying=CARRYING[int(np.argmax(m[M_CARRYING]))],
                phase=PHASES[int(np.argmax(m[M_PHASE]))])
        return dict(me=me, role=CARRIER if me < self.n_carriers else PICKER, positions=positions,
                    target=self.target(o[L["target"]]),
                    carrying=CARRYING[int(np.argmax(o[L["carrying"]]))],
                    phase=PHASES[int(np.argmax(o[L["phase"]]))],
                    requests=o[L["requests"]] > 0.5, occupied=o[L["occupied"]] > 0.5, messages=msgs)


def picker_zones(core) -> Dict[int, FrozenSet[Cell]]:
    """agent index -> storage cells of that picker's zone (the TA-RWARE heuristic's split)."""
    n_c, n_p = core.config.n_carriers, core.config.n_pickers
    sections = [flatten_list(s) for s in split_list(core.raw.rack_groups, n_p)]
    zones = {n_c + p: frozenset((int(r), int(c)) for r, c in sections[p]) for p in range(n_p)}
    cells = [c for z in zones.values() for c in z]
    assert len(cells) == len(set(cells)) and set(cells) == core.storage_rowcol_set, "zones must partition storage"
    return zones


class ScriptedPolicy:
    """act(obs, mask) -> action index. `use_messages` selects the B (True) or A (False) rule."""

    def __init__(self, use_messages: bool, layout: ObsLayout, grid_shape: Tuple[int, int],
                 index_to_rowcol: Dict[str, List[Cell]], wait_index: Dict[str, int], n_storage: int,
                 n_carriers: int, zones: Optional[Dict[int, FrozenSet[Cell]]] = None):
        self.use_messages = bool(use_messages)
        self.reader = ObsReader(layout, grid_shape, n_carriers)
        self.cells = {r: list(v) for r, v in index_to_rowcol.items()}
        self.wait = dict(wait_index)
        self.n_storage = n_storage
        self.n_carriers = n_carriers
        # None = one picker whose zone is every storage cell
        self.zones = None if zones is None else {int(j): frozenset(z) for j, z in zones.items()}

    @classmethod
    def from_env(cls, env, use_messages: bool) -> "ScriptedPolicy":
        """Copies only static tables from a MessageEnv (layout, grid size, action cells)."""
        return cls(use_messages, env.layout, env.grid_shape,
                   {r: env.amap.index_to_rowcol[r] for r in (CARRIER, PICKER)},
                   {r: env.amap.wait(r) for r in (CARRIER, PICKER)}, env.core.n_storage, env.n_carriers,
                   picker_zones(env.core))

    # ------------------------------------------------------------------
    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        s = self.reader.read(obs)
        if s["role"] == CARRIER:
            return self._carrier(s, mask)
        return self._picker(s, mask)

    def _nearest(self, role: str, options, origin: Cell) -> int:
        cells = self.cells[role]
        return min(options, key=lambda k: (manhattan(cells[k], origin), k))

    def _carrier(self, s, mask) -> int:
        role, wait = CARRIER, self.wait[CARRIER]
        me, here = s["me"], s["positions"][s["me"]]
        valid = [int(k) for k in np.flatnonzero(mask) if k != wait]
        cells = self.cells[role]
        # W-step check at the service cell: keep waiting (the own target is unmasked)
        if s["target"] is not None and s["target"] == here:
            k = cells.index(here)
            if mask[k]:
                return k
        if s["carrying"] == NONE:
            requests = [k for k in valid if k < self.n_storage]
            if self.use_messages:
                claimed = {m["target"] for j, m in s["messages"].items()
                           if j < self.n_carriers and m is not None and m["target"] is not None}
                free = [k for k in requests if cells[k] not in claimed]
                if free:
                    return self._nearest(role, free, here)
                if requests and mask[wait]:
                    return wait
            if requests:
                return self._nearest(role, requests, here)
            return wait if mask[wait] else self._nearest(role, valid, here)
        # holding a shelf: dispatch (requested) or empty storage cell (delivered); never wait
        return self._nearest(role, valid, here)

    def _picker(self, s, mask) -> int:
        role, wait = PICKER, self.wait[PICKER]
        cells = self.cells[role]
        here = s["positions"][s["me"]]
        zone = None if self.zones is None else self.zones[s["me"]]
        in_zone = (lambda cell: True) if zone is None else (lambda cell: cell in zone)  # noqa: E731
        valid = [int(k) for k in np.flatnonzero(mask) if k != wait and in_zone(cells[k])]
        if self.use_messages:
            carriers = sorted(range(self.n_carriers),
                              key=lambda j: (manhattan(s["positions"][j], here), j))
            for j in carriers:
                m = s["messages"].get(j)
                if m is None or m["phase"] not in (TRAVELLING, WAITING) or m["target"] is None:
                    continue
                if not in_zone(m["target"]):  # also skips dispatch targets (never in a zone)
                    continue
                if m["target"] == here:
                    return wait  # the announced cell is the picker's own cell: stay
                k = cells.index(m["target"]) if m["target"] in cells else None
                if k is not None and mask[k]:
                    return k
        # No-message rule: candidate closest to any carrier (own cell included -> wait there)
        own_k = cells.index(here) if here in cells and in_zone(here) else None
        options = list(valid)
        if own_k is not None and (s["requests"][own_k] or not s["occupied"][own_k]):
            options.append(own_k)
        if not options:
            return wait
        carriers = [s["positions"][j] for j in range(self.n_carriers)]
        best = min(options, key=lambda k: (min(manhattan(cells[k], p) for p in carriers), k))
        return wait if best == own_k else best
