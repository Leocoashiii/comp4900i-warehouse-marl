"""Test-only centralized greedy controller that drives WarehouseCore with raw action ids. It reads every agent's
state, so it is not a project baseline; it only produces deliveries for the core tests."""

from src.envs.core import WarehouseCore


def _dist(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def greedy_actions(core: WarehouseCore):
    raw = core.raw
    n_c = core.config.n_carriers
    carriers, pickers = raw.agents[:n_c], raw.agents[n_c:]
    actions = [0] * core.n_agents
    taken = {c.target for c in carriers if c.busy}

    requested_cells = [(s.y, s.x) for s in raw.request_queue
                       if all(c.carrying_shelf is not s for c in carriers)]
    empty = raw.get_empty_shelf_information()
    empty_cells = [core.id_to_rowcol[i] for i, e in zip(core.storage_ids, empty) if e]

    for i, c in enumerate(carriers):
        if c.busy:
            continue
        pos = (c.y, c.x)
        if c.carrying_shelf is None:
            options = [rc for rc in requested_cells if core.rowcol_to_id[rc] not in taken]
        elif c.carrying_shelf in raw.request_queue:
            options = [core.id_to_rowcol[g] for g in core.dispatch_ids]
        else:
            options = [rc for rc in empty_cells if core.rowcol_to_id[rc] not in taken]
        options = [rc for rc in options if rc != pos]
        if options:
            best = min(options, key=lambda rc: _dist(rc, pos))
            actions[i] = core.rowcol_to_id[best]
            taken.add(actions[i])

    # Pickers follow the first carrier heading to (or waiting at) a storage cell.
    storage_targets = [c.target for c in carriers if c.target in core.storage_ids]
    for j, p in enumerate(pickers):
        if p.busy or not storage_targets:
            continue
        tgt = storage_targets[0]
        if core.id_to_rowcol[tgt] != (p.y, p.x):
            actions[n_c + j] = tgt
    return actions
