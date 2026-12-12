"""Tests for src/envs/core.py (Report §3.1-3.2): env construction, team reward, horizon."""

import numpy as np
import pytest

from src.envs.core import CoreConfig, WarehouseCore
from tests.greedy import greedy_actions


def snapshot(core):
    """Everything that defines the current state, as plain Python values."""
    agents = tuple((int(a.x), int(a.y), a.dir.name, a.busy, a.target,
                    a.carrying_shelf.id if a.carrying_shelf else None) for a in core.agents)
    requests = tuple(s.id for s in core.request_queue)
    return agents, requests


def run_greedy(core, seed, steps):
    core.reset(seed)
    rewards, infos, states = [], [], []
    for _ in range(steps):
        r, term, trunc, info = core.step(greedy_actions(core))
        rewards.append(r)
        infos.append(info)
        states.append(snapshot(core))
        if trunc:
            break
    return rewards, infos, states


# ---------------------------------------------------------------- construction
def test_layout_and_roles():
    core = WarehouseCore()
    core.reset(seed=0)
    assert core.n_agents == 3
    assert core.n_storage == 48 and core.n_dispatch == 6
    assert core.dispatch_ids == list(range(1, 7))
    assert core.storage_ids == list(range(7, 55))
    assert core.grid_shape == (15, 14)
    assert len(core.request_queue) == 2  # R = 2, not the registered default of 20
    assert [a.type.name for a in core.agents] == ["AGV", "AGV", "PICKER"]


def test_request_count_is_configurable():
    core = WarehouseCore(CoreConfig(n_requests=3))
    core.reset(seed=0)
    assert len(core.request_queue) == 3


# ---------------------------------------------------------------- reproducibility
def test_reset_is_reproducible_from_seed():
    core = WarehouseCore()
    core.reset(seed=7)
    first = snapshot(core)
    core.reset(seed=123)
    other = snapshot(core)
    core.reset(seed=7)
    assert snapshot(core) == first
    assert other != first


def test_same_seed_and_actions_give_same_trajectory():
    a = run_greedy(WarehouseCore(), seed=11, steps=300)
    b = run_greedy(WarehouseCore(), seed=11, steps=300)
    assert a[0] == b[0]  # rewards
    assert a[2] == b[2]  # full state every step


def test_reset_requires_seed():
    with pytest.raises(ValueError):
        WarehouseCore().reset(seed=None)


# ---------------------------------------------------------------- team reward
def test_team_reward_equals_deliveries_and_has_no_step_penalty():
    rewards, infos, _ = run_greedy(WarehouseCore(), seed=0, steps=500)
    assert all(r == info["shelf_deliveries"] for r, info in zip(rewards, infos))
    assert all(isinstance(r, int) and r >= 0 for r in rewards)
    assert sum(rewards) >= 5, "greedy driver should deliver several shelves in 500 steps"


def test_each_request_is_rewarded_once():
    """A delivered shelf leaves the request queue, so carrying it on gives no more reward."""
    core = WarehouseCore()
    core.reset(seed=0)
    total = 0
    for _ in range(500):
        before = {s.id for s in core.request_queue}
        r, _, trunc, _ = core.step(greedy_actions(core))
        after = {s.id for s in core.request_queue}
        assert r == len(before - after)  # reward == requests that left the queue this step
        total += r
        if trunc:
            break
    assert total > 0


def test_delivery_reward_on_manual_cycle():
    """Carrier 0 + picker load request 0, carrier drives to a dispatch station: reward 1 once."""
    core = WarehouseCore()
    core.reset(seed=3)
    c, p = core.agents[0], core.agents[2]
    shelf = core.request_queue[0]
    sid = core.rowcol_to_id[(shelf.y, shelf.x)]
    for _ in range(200):
        acts = [sid if not c.busy and c.carrying_shelf is None else 0, 0,
                sid if not p.busy and (p.y, p.x) != (shelf.y, shelf.x) else 0]
        r, *_ = core.step(acts)
        assert r == 0
        if c.carrying_shelf is shelf:
            break
    assert c.carrying_shelf is shelf
    total = 0
    for _ in range(60):
        r, *_ = core.step([1 if not c.busy else 0, 0, 0])
        total += r
    assert total == 1
    assert c.carrying_shelf is shelf  # still held: returning is a separate leg
    assert shelf not in core.request_queue


# ---------------------------------------------------------------- horizon
@pytest.mark.parametrize("horizon", [5, 500])
def test_truncation_exactly_at_horizon(horizon):
    core = WarehouseCore(CoreConfig(horizon=horizon))
    core.reset(seed=1)
    for t in range(1, horizon + 1):
        _, term, trunc, info = core.step([0, 0, 0])
        assert term is False
        assert trunc == (t == horizon)
        assert info["t"] == t
    with pytest.raises(RuntimeError):
        core.step([0, 0, 0])
    core.reset(seed=1)  # a new episode works after the end
    core.step([0, 0, 0])


def test_step_rejects_bad_actions():
    core = WarehouseCore()
    core.reset(seed=0)
    with pytest.raises(ValueError):
        core.step([0, 0])
    with pytest.raises(ValueError):
        core.step([0, 0, 55])
