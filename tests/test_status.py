"""Tests for the phase definitions in src/envs/status.py (Report §3.1-3.2)."""

import numpy as np
import pytest

from src.envs.decisions import DecisionEnv
from src.envs.status import (SERVICING, TRAVELLING, WAITING, carrying_of, is_waiting,
                             service_starting)
from tests.policies import nearest_policy


def run_episode(seed):
    """Nearest-policy episode; per step: phases, serviced flags, positions, busy, path lengths, carrying."""
    env = DecisionEnv()
    need = env.reset(seed)
    log = []
    while True:
        _, truncated, info, need = env.step({i: nearest_policy(env, i) for i in need})
        core = env.core
        log.append(dict(
            phases=info["phases"], serviced=info["serviced"],
            pos=[core.agent_rowcol(i) for i in range(3)],
            busy=[a.busy for a in core.agents], path=[len(a.path) for a in core.agents],
            carrying=[carrying_of(core, i) for i in range(3)],
            waiting=[is_waiting(core, i) for i in range(3)],
            starting=[service_starting(core, i) for i in range(3)],
            on_storage=[core.agent_rowcol(i) in core.storage_rowcol_set for i in range(3)],
            on_dispatch=[core.agent_rowcol(i) in core.dispatch_rowcols for i in range(3)]))
        if truncated:
            return env, log


@pytest.fixture(scope="module", params=[0, 1])
def episode(request):
    return run_episode(request.param)


def test_step_before_service_both_servicing_not_waiting(episode):
    """carrier and picker on the same storage cell, the step before the load/unload:
    both are servicing, neither is waiting (so the step is not in the waiting metric)."""
    _, log = episode
    found = 0
    for t, s in enumerate(log[:-1]):
        for c in range(2):
            if s["busy"][c] and s["path"][c] == 0 and s["on_storage"][c] and s["pos"][c] == s["pos"][2]:
                found += 1
                assert s["phases"][c] == SERVICING and s["phases"][2] == SERVICING
                assert not s["waiting"][c] and not s["waiting"][2]
                assert s["phases"][c] != WAITING and s["phases"][2] != WAITING
                nxt = log[t + 1]  # the load/unload happens on the next step ...
                assert nxt["serviced"][c] and nxt["serviced"][2]
                assert nxt["phases"][c] == SERVICING and nxt["phases"][2] == SERVICING  # ... 2 steps
    assert found >= 5


def test_every_load_and_unload_has_two_servicing_steps(episode):
    _, log = episode
    events = 0
    for t in range(1, len(log)):
        for c in range(2):
            if log[t]["serviced"][c]:
                events += 1
                assert log[t]["phases"][c] == SERVICING and log[t - 1]["phases"][c] == SERVICING
                assert log[t - 1]["starting"][c]
                assert log[t]["carrying"][c] != log[t - 1]["carrying"][c]
    assert events >= 10


def test_arrival_at_dispatch_stays_travelling(episode):
    """one step before the delivery is counted the carrier stays travelling (delivery is not service)."""
    _, log = episode
    found = 0
    for t, s in enumerate(log[:-1]):
        for c in range(2):
            if s["busy"][c] and s["path"][c] == 0 and s["on_dispatch"][c]:
                found += 1
                assert s["phases"][c] == TRAVELLING and not s["starting"][c]
                assert s["carrying"][c] == "requested"
                assert log[t + 1]["carrying"][c] == "delivered"
                assert log[t + 1]["phases"][c] != SERVICING
    assert found >= 5


def test_waiting_only_without_partner(episode):
    _, log = episode
    for s in log:
        for c in range(2):
            if s["phases"][c] == WAITING:
                assert s["on_storage"][c] and s["pos"][c] != s["pos"][2]
        if s["phases"][2] == WAITING:
            assert s["path"][2] == 1
