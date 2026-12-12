"""Tests for parking cells = TA-RWARE highway cells minus dispatch cells (Report §3.1-3.2), used only by the carrier
`wait` mask and the forced exit; raw.highways is untouched."""

import numpy as np
import pytest

from src.envs.actions import (CARRIER, DELIVERED, NONE, ActionMap, OwnState, compute_mask,
                              nearest_parking_cell, public_info)
from src.envs.core import WarehouseCore
from src.envs.decisions import DecisionEnv


@pytest.fixture(scope="module")
def core():
    c = WarehouseCore()
    c.reset(0)
    return c


def test_dispatch_cells_are_highway_in_tarware_but_not_parking(core):
    for rc in core.dispatch_rowcols:
        assert core.is_highway(rc)  # the env's own fact
        assert not core.is_parking(rc)
    assert set(core.parking_cells) == set(core.highway_cells) - set(core.dispatch_rowcols)
    assert np.array_equal(core.parking, core.highway & ~np.isin(
        np.arange(core.highway.size).reshape(core.highway.shape),
        [r * core.highway.shape[1] + c for r, c in core.dispatch_rowcols]))


def test_raw_highways_untouched(core):
    fresh = WarehouseCore()
    assert np.array_equal(np.asarray(core.raw.highways), np.asarray(fresh.raw.highways))
    assert all(core.raw.highways[rc] == 1 for rc in core.dispatch_rowcols)


def test_no_wait_for_empty_carrier_on_dispatch_cell(core):
    amap = ActionMap(core)
    pub = public_info(core)
    for rc in core.dispatch_rowcols:
        res = compute_mask(OwnState(CARRIER, rc, NONE, core.is_parking(rc)), pub, amap)
        assert not res.mask[amap.wait(CARRIER)]
        assert res.mask[:amap.n_storage].any()  # the requests remain
    # with no visible request the carrier on a dispatch cell is forced out, never given an empty mask
    no_req = type(pub)(request_flags=np.zeros_like(pub.request_flags), empty_flags=pub.empty_flags)
    res = compute_mask(OwnState(CARRIER, core.dispatch_rowcols[0], NONE, False), no_req, amap)
    assert res.forced_exit and not res.mask.any()


def test_wait_still_allowed_on_parking_cell(core):
    amap = ActionMap(core)
    rc = core.parking_cells[0]
    res = compute_mask(OwnState(CARRIER, rc, NONE, True), public_info(core), amap)
    assert res.mask[amap.wait(CARRIER)]
    pub = public_info(core)
    empty = np.zeros_like(pub.empty_flags)
    empty[0] = True  # a carried shelf always leaves one empty cell
    res = compute_mask(OwnState(CARRIER, rc, DELIVERED, True),
                       type(pub)(request_flags=pub.request_flags, empty_flags=empty), amap)
    assert not res.mask[amap.wait(CARRIER)] and res.mask[0]  # holding a shelf: never wait


def test_forced_exit_from_dispatch_neighbourhood_ends_on_parking_cell(core, monkeypatch):
    """A carrier standing on a dispatch cell is sent to a parking cell, never to another dispatch cell."""
    for rc in core.dispatch_rowcols:
        monkeypatch.setattr(core, "agent_rowcol", lambda i, rc=rc: rc if i == 0 else (0, 0))
        cell = nearest_parking_cell(core, 0)
        assert core.is_parking(cell) and cell not in core.dispatch_rowcols
        assert abs(cell[0] - rc[0]) + abs(cell[1] - rc[1]) == 1  # a free parking cell is next door


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_episode_waits_and_exits_only_on_parking_cells(seed):
    rng = np.random.default_rng(seed)
    env = DecisionEnv()
    need = env.reset(seed)
    while True:
        decisions = {i: int(rng.choice(np.flatnonzero(env.mask(i)))) for i in need}
        for i, k in decisions.items():
            if i < env.n_carriers and k == env.amap.wait(CARRIER):
                assert env.core.is_parking(env.core.agent_rowcol(i))
        _, truncated, info, need = env.step(decisions)
        for i in info["forced_exits"]:
            assert env.core.is_parking(env.ctl[i].exit_cell)
        if truncated:
            break
