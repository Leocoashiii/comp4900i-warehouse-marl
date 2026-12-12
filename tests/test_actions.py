"""Tests for src/envs/actions.py (Report §3.1-3.2): action mapping and role masks."""

import copy
import inspect
import random
from collections import Counter

import numpy as np
import pytest

from src.envs.actions import (CARRIER, DELIVERED, NONE, PICKER, REQUESTED, ActionMap, MaskResult,
                              OwnState, PublicInfo, agent_mask, compute_mask, forced_exit,
                              own_state, role_of)
from src.envs.core import WarehouseCore
from tests.greedy import greedy_actions

SEEDS = (0, 1, 2)
STEPS = 300


@pytest.fixture(scope="module")
def core():
    c = WarehouseCore()
    c.reset(seed=0)
    return c


@pytest.fixture(scope="module")
def amap(core):
    return ActionMap(core)


def sampled_states(seeds=SEEDS, steps=STEPS, release_prob=0.05):
    """Yield one WarehouseCore at many states, driven by the test-only greedy controller.

    Busy agents are randomly released (as the claim rule will do) so that decisions also happen
    mid-route and on rack cells. Uses its own Generator, never the global np.random.
    The same object is mutated after each yield: use it before asking for the next state.
    """
    rng = np.random.default_rng(1234)
    for seed in seeds:
        c = WarehouseCore()
        c.reset(seed)
        for _ in range(steps):
            yield c
            for i, a in enumerate(c.agents):
                if a.busy and rng.random() < release_prob:
                    c.release(i)
            c.step(greedy_actions(c))


def decision_states(amap):
    """(core, agent index, MaskResult) for every non-busy agent in the sampled states."""
    for c in sampled_states():
        for i, a in enumerate(c.agents):
            if not a.busy:
                yield c, i, agent_mask(c, amap, i)


def step_copy(c, actions):
    """Step a deep copy without touching the global RNGs the real env draws requests from."""
    np_state, py_state = np.random.get_state(), random.getstate()
    try:
        c2 = copy.deepcopy(c)
        c2.step(actions)
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)
    return c2


def valid_indices(mask):
    return [int(k) for k in np.flatnonzero(mask)]


# ------------------------------------------------------------------ action mapping
def test_action_map_sizes_and_layout(core, amap):
    assert amap.n_actions(CARRIER) == 55 and amap.n_actions(PICKER) == 49
    assert amap.wait(CARRIER) == 54 and amap.wait(PICKER) == 48
    assert [amap.to_env(CARRIER, k) for k in range(48)] == list(range(7, 55))
    assert [amap.to_env(CARRIER, k) for k in range(48, 54)] == list(range(1, 7))
    assert [amap.to_env(PICKER, k) for k in range(48)] == list(range(7, 55))
    assert amap.to_env(CARRIER, 54) == 0 and amap.to_env(PICKER, 48) == 0


def test_action_map_round_trip_and_no_dispatch_for_picker(amap):
    for role in (CARRIER, PICKER):
        for k in range(amap.n_actions(role)):
            assert amap.from_env(role, amap.to_env(role, k)) == k
    picker_env_ids = {amap.to_env(PICKER, k) for k in range(amap.n_actions(PICKER))}
    assert picker_env_ids.isdisjoint(range(1, 7))
    with pytest.raises(ValueError):
        amap.to_env(PICKER, 49)


def test_index_of_cell_matches_env_coordinates(core, amap):
    for role in (CARRIER, PICKER):
        for k in range(amap.n_actions(role) - 1):
            rc = core.id_to_rowcol[amap.to_env(role, k)]
            assert amap.index_of_cell(role, rc) == k
    assert amap.index_of_cell(CARRIER, core.parking_cells[0]) is None


# --------------------------------------------------------- public information
def test_public_info_matches_env_and_carried_count():
    for c in sampled_states(steps=150):
        req = c.request_flags()
        assert np.array_equal(req, c.raw.get_shelf_request_information().astype(bool))
        n_carried = sum(a.carrying_shelf is not None for a in c.agents)
        assert int(c.empty_flags().sum()) == n_carried
        assert not (req & c.empty_flags()).any()


# ---------------------------------------------------- masks on synthetic input
def _public(core, requested=(), empty=()):
    req = np.zeros(core.n_storage, dtype=bool)
    emp = np.zeros(core.n_storage, dtype=bool)
    req[list(requested)] = True
    emp[list(empty)] = True
    return PublicInfo(request_flags=req, empty_flags=emp)


def test_candidate_sets(core, amap):
    highway = core.parking_cells[0]
    pub = _public(core, requested=(3, 20), empty=(7,))
    empty_carrier = compute_mask(OwnState(CARRIER, highway, NONE, True), pub, amap)
    assert valid_indices(empty_carrier.mask) == [3, 20, 54]
    holding_req = compute_mask(OwnState(CARRIER, highway, REQUESTED, True), pub, amap)
    assert valid_indices(holding_req.mask) == list(range(48, 54))  # no wait
    holding_del = compute_mask(OwnState(CARRIER, highway, DELIVERED, True), pub, amap)
    assert valid_indices(holding_del.mask) == [7]  # no wait
    picker = compute_mask(OwnState(PICKER, highway, NONE, True), pub, amap)
    assert valid_indices(picker.mask) == [3, 7, 20, 48]
    assert not any(r.forced_exit for r in (empty_carrier, holding_req, holding_del, picker))


def test_own_cell_masked_and_no_wait_on_rack_cell(core, amap):
    rack = core.storage_rowcols[3]
    pub = _public(core, requested=(3, 20))
    r = compute_mask(OwnState(CARRIER, rack, NONE, False), pub, amap)
    assert valid_indices(r.mask) == [20]  # own cell (3) and wait masked
    goal = core.id_to_rowcol[1]  # dispatch cell: own index masked for a carrier holding a requested shelf
    r = compute_mask(OwnState(CARRIER, goal, REQUESTED, False), pub, amap)
    assert valid_indices(r.mask) == list(range(49, 54))


def test_scenario_gives_forced_exit_not_empty_mask(core, amap):
    """Empty carrier on rack cell X whose shelf is the only visible request: nothing valid -> forced exit."""
    rack = core.storage_rowcols[3]
    r = compute_mask(OwnState(CARRIER, rack, NONE, False), _public(core, requested=(3,)), amap)
    assert r.forced_exit and not r.mask.any()


def test_picker_always_has_wait_even_on_rack_cell(core, amap):
    rack = core.storage_rowcols[3]
    r = compute_mask(OwnState(PICKER, rack, NONE, False), _public(core, requested=(3,)), amap)
    assert valid_indices(r.mask) == [48] and not r.forced_exit


def test_mask_signature_has_no_access_to_other_agents():
    assert list(inspect.signature(compute_mask).parameters) == ["own", "public", "amap"]
    # `lost` is the carrier's own memory of claims it lost, not another agent's state.
    assert set(OwnState.__dataclass_fields__) == {"role", "rowcol", "carrying", "on_parking", "lost"}
    assert set(PublicInfo.__dataclass_fields__) == {"request_flags", "empty_flags"}


def test_lost_shelves_masked_for_empty_carrier_only(core, amap):
    highway = core.parking_cells[0]
    pub = _public(core, requested=(3, 20), empty=(5, 7))
    r = compute_mask(OwnState(CARRIER, highway, NONE, True, lost=frozenset({3})), pub, amap)
    assert valid_indices(r.mask) == [20, 54]
    rack = core.storage_rowcols[20]  # on the other request's cell: nothing left -> forced exit
    r = compute_mask(OwnState(CARRIER, rack, NONE, False, lost=frozenset({3})), pub, amap)
    assert r.forced_exit
    # The lost-claim memory only filters requests: a carrier holding a delivered shelf keeps every empty cell
    r = compute_mask(OwnState(CARRIER, highway, DELIVERED, True, lost=frozenset({5})), pub, amap)
    assert valid_indices(r.mask) == [5, 7]


# ------------------------------------------------------- masks on real states
def test_every_unmasked_action_makes_the_agent_busy(amap):
    checked = Counter()
    for c, i, res in decision_states(amap):
        role = role_of(c, i)
        for k in valid_indices(res.mask):
            if k == amap.wait(role):
                continue
            actions = [0] * c.n_agents
            actions[i] = amap.to_env(role, k)
            c2 = step_copy(c, actions)
            a2 = c2.agents[i]
            assert a2.busy and a2.target == actions[i], (role, own_state(c, i), k)
            checked[role] += 1
    assert checked[CARRIER] > 100 and checked[PICKER] > 50, checked


def test_masks_match_candidate_sets_and_are_never_empty(amap):
    seen = Counter()
    for c, i, res in decision_states(amap):
        own = own_state(c, i)
        role = own.role
        seen[(role, own.carrying, own.on_parking)] += 1
        valid = set(valid_indices(res.mask))
        req = set(np.flatnonzero(c.raw.get_shelf_request_information()))  # env's own vector
        own_idx = amap.index_of_cell(role, own.rowcol)
        if role == PICKER:
            expected = req | set(np.flatnonzero(c.empty_flags())) | {48}
        elif own.carrying == NONE:
            expected = req | ({54} if own.on_parking else set())
        elif own.carrying == REQUESTED:
            expected = set(range(48, 54))
        else:
            expected = set(np.flatnonzero(c.empty_flags()))
        expected.discard(own_idx)
        assert valid == expected, (own, sorted(valid), sorted(expected))
        assert res.mask.any() or (res.forced_exit and role == CARRIER and not own.on_parking)
    # the sample must reach the interesting cases, or the test above proves little
    assert seen[(CARRIER, NONE, False)] > 0, seen  # empty carrier on a rack cell
    assert seen[(CARRIER, REQUESTED, False)] > 0, seen
    assert seen[(CARRIER, DELIVERED, False)] > 0, seen
    assert seen[(PICKER, NONE, True)] > 0, seen


def test_masks_ignore_other_agents_hidden_state(amap):
    """Scramble everything private about the other agents; every mask must stay the same."""
    rng = np.random.default_rng(7)
    n = 0
    for c, i, res in decision_states(amap):
        c2 = copy.deepcopy(c)
        for j, a in enumerate(c2.agents):
            if j == i:
                continue
            a.target = int(rng.integers(0, 55))
            a.path = [(int(rng.integers(0, 14)), int(rng.integers(0, 15)))]
            a.busy = not a.busy
            a.has_delivered = not a.has_delivered
        res2 = agent_mask(c2, amap, i)
        assert np.array_equal(res.mask, res2.mask) and res.forced_exit == res2.forced_exit
        n += 1
    assert n > 100


# ---------------------------------------------------------------- forced exit
def _carrier_waits_alone_on_request(seed=3):
    c = WarehouseCore()
    c.reset(seed)
    a = c.agents[0]
    req = c.request_queue[0]
    rid = c.rowcol_to_id[(req.y, req.x)]
    for _ in range(100):
        c.step([rid if not a.busy else 0, 0, 0])
        if (a.y, a.x) == (req.y, req.x) and a.req_action.name == "TOGGLE_LOAD":
            return c, rid
    raise AssertionError("carrier never reached the requested shelf")


def test_forced_exit_empty_carrier_reaches_highway_and_is_freed():
    c, _ = _carrier_waits_alone_on_request()
    assert not c.is_parking(c.agent_rowcol(0))
    cell = forced_exit(c, 0)
    assert c.is_parking(cell) and c.agents[0].busy
    for _ in range(30):
        c.step([0, 0, 0])
        if not c.agents[0].busy:
            break
    assert c.agent_rowcol(0) == cell and not c.agents[0].busy


def test_forced_exit_carrier_with_shelf_must_be_released_by_wrapper():
    """the env never frees a carrier holding a shelf on a highway cell."""
    c, rid = _carrier_waits_alone_on_request()
    a, p = c.agents[0], c.agents[2]
    pick = c.agent_rowcol(0)
    for _ in range(100):
        c.step([0, 0, rid if not p.busy and c.agent_rowcol(2) != pick else 0])
        if a.carrying_shelf is not None:
            break
    assert a.carrying_shelf is not None
    cell = forced_exit(c, 0)
    for _ in range(30):
        c.step([0, 0, 0])
    assert c.agent_rowcol(0) == cell and a.path == [] and a.busy  # stuck until released
    c.release(0)
    assert not a.busy


def test_nearest_parking_cell_skips_cells_with_agents():
    c, _ = _carrier_waits_alone_on_request()
    from src.envs.actions import nearest_parking_cell
    first = nearest_parking_cell(c, 0)
    # put another agent on that cell (positions are public) and ask again
    other = c.agents[1]
    other.x, other.y = first[1], first[0]
    assert nearest_parking_cell(c, 0) != first
