"""Tests for src/envs/decisions.py (Report §3.1-3.2): decision points, keep waiting, picker timeout, forced exit."""

from collections import Counter

import numpy as np
import pytest

from src.envs.actions import CARRIER, DELIVERED, PICKER, REQUESTED, agent_mask, own_state
from src.envs.core import CoreConfig
from src.envs.decisions import (COMMITTED, DECIDE, FORCED_EXIT, R_ENV_FREE, R_FORCED_EXIT_DONE,
                                R_REQUESTS_CHANGED, R_RESET, R_W_CHECK, R_WAIT_END, WAIT,
                                DecisionEnv)

W = 8


def valid(mask):
    return [int(k) for k in np.flatnonzero(mask)]


def request_index(env, q=0):
    s = env.core.request_queue[q]
    return env.amap.index_of_cell(CARRIER, (s.y, s.x))


def run(env, need, choose, max_steps=200, stop=lambda env, info: False):
    """Drive env with choose(env, i) -> action index for each deciding agent.

    Agents at a W-step check keep their target unless choose returns something else.
    Returns (need, list of (t, info)) up to and including the step where stop() is True.
    """
    log = []
    for _ in range(max_steps):
        decisions = {i: choose(env, i) for i in need}
        _, truncated, info, need = env.step(decisions)
        log.append((env.core.t, info))
        if stop(env, info) or truncated:
            break
    return need, log


def keep_or_wait(env, i):
    """Keep the target at a W-step check, otherwise wait (always valid on the spawn highway cell)."""
    c = env.ctl[i]
    if c.w_check:
        return c.target
    return env.amap.wait(CARRIER if i < 2 else PICKER)


# ---------------------------------------------------------------- basics
def test_reset_everyone_decides_with_e2_masks():
    env = DecisionEnv()
    need = env.reset(seed=0)
    assert need == [0, 1, 2]
    for i in need:
        assert env.ctl[i].reason == R_RESET
        assert np.array_equal(env.mask(i), agent_mask(env.core, env.amap, i).mask)


def test_step_rejects_wrong_agents_and_masked_actions():
    env = DecisionEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step({0: env.amap.wait(CARRIER)})  # agents 1 and 2 missing
    bad = int(np.flatnonzero(~env.mask(0))[0])
    with pytest.raises(ValueError):
        env.step({0: bad, 1: env.amap.wait(CARRIER), 2: env.amap.wait(PICKER)})


def test_travelling_agent_is_not_asked_to_decide():
    env = DecisionEnv()
    env.reset(seed=3)
    k = request_index(env)
    need, log = run(env, [0, 1, 2], lambda e, i: k if i == 0 and e.ctl[0].mode == DECIDE
                    and e.ctl[0].reason == R_RESET else keep_or_wait(e, i), max_steps=5)
    assert env.ctl[0].mode == COMMITTED and env.core.agents[0].busy
    assert all(0 not in info["decisions"] for _, info in log)


# ------------------------------------------------------------------ wait
def test_wait_lasts_exactly_w_steps_when_requests_do_not_change():
    env = DecisionEnv(wait_steps=W)
    need = env.reset(seed=0)
    wait = {0: env.amap.wait(CARRIER), 1: env.amap.wait(CARRIER), 2: env.amap.wait(PICKER)}
    for t in range(1, W + 1):
        _, _, info, need = env.step(wait if t == 1 else {})
        if t < W:
            assert need == [] and info["decisions"] == {}
    assert need == [0, 1, 2]
    assert set(info["decisions"].values()) == {R_WAIT_END}


def test_wait_ends_early_when_request_flags_change():
    env = DecisionEnv(wait_steps=W)
    env.reset(seed=0)
    wait = {0: env.amap.wait(CARRIER), 1: env.amap.wait(CARRIER), 2: env.amap.wait(PICKER)}
    env.step(wait)
    # Replace one request by a shelf that is neither requested nor carried (as a delivery would).
    raw = env.core.raw
    new = next(s for s in raw.shelfs if s not in raw.request_queue)
    raw.request_queue[0] = new
    _, _, info, need = env.step({})
    assert need == [0, 1, 2]
    assert set(info["decisions"].values()) == {R_REQUESTS_CHANGED}


# ------------------------------------------------- keep waiting works
def _carrier_waiting_alone(seed=3, n_checks=2):
    """Carrier 0 commits to request 0 and waits there alone through n_checks W-step checks."""
    env = DecisionEnv(wait_steps=W)
    need = env.reset(seed)
    k = request_index(env)
    first = {0: k, 1: env.amap.wait(CARRIER), 2: env.amap.wait(PICKER)}
    env.step(first)
    need = env.need_decision()
    checks = []

    def stop(e, info):
        if info["decisions"].get(0) == R_W_CHECK:
            checks.append(e.core.t)
        return len(checks) >= n_checks

    need, _ = run(env, need, keep_or_wait, max_steps=120, stop=stop)
    return env, need, k, checks


def test_t1_w_checks_come_every_w_steps():
    env, need, k, checks = _carrier_waiting_alone(n_checks=3)
    assert np.diff(checks).tolist() == [W, W]
    assert 0 in need and env.ctl[0].w_check and env.ctl[0].target == k
    m = env.mask(0)
    assert m[k]  # own cell unmasked only at the check
    assert not agent_mask(env.core, env.amap, 0).mask[k]


def test_t1_keep_waiting_leaves_env_untouched_and_picker_can_load_later():
    env, need, k, _ = _carrier_waiting_alone()
    a = env.core.agents[0]
    before = (a.busy, a.target, list(a.path), (a.x, a.y), a.req_action.name)
    decisions = {i: keep_or_wait(env, i) for i in need}
    assert decisions[0] == k
    env.step(decisions)
    assert (a.busy, a.target, list(a.path), (a.x, a.y)) == before[:4]
    assert a.req_action.name == "TOGGLE_LOAD" and env.ctl[0].mode == COMMITTED

    # Now the picker comes; the carrier is still there and loads.
    def choose(e, i):
        if i == 2 and not e.ctl[2].w_check and e.core.agents[0].carrying_shelf is None:
            return k  # same storage index for the picker
        return keep_or_wait(e, i)

    _, log = run(env, env.need_decision(), choose, max_steps=80,
                 stop=lambda e, info: e.core.agents[0].carrying_shelf is not None)
    assert a.carrying_shelf is not None
    assert own_state(env.core, 0).carrying == REQUESTED
    # the load frees the carrier: a normal decision point with dispatch stations only
    assert log[-1][1]["decisions"].get(0) == R_ENV_FREE and 0 in env.need_decision()
    assert valid(env.mask(0)) == list(range(48, 54))


def test_w_check_with_new_target_releases_and_retargets():
    env, need, k, _ = _carrier_waiting_alone(n_checks=1)
    k2 = request_index(env, 1)
    assert env.mask(0)[k2]
    decisions = {i: keep_or_wait(env, i) for i in need}
    decisions[0] = k2
    start = env.core.agent_rowcol(0)
    env.step(decisions)
    a = env.core.agents[0]
    assert a.busy and a.target == env.amap.to_env(CARRIER, k2) and env.ctl[0].target == k2
    _until(env, keep_or_wait, lambda e: e.core.agent_rowcol(0) != start, max_steps=10)


# --------------------------------------------- picker built-in timeout
def test_picker_waiting_alone_gets_w_checks_then_env_timeout():
    env = DecisionEnv(wait_steps=W)
    env.reset(seed=3)
    k = request_index(env)
    env.step({0: env.amap.wait(CARRIER), 1: env.amap.wait(CARRIER), 2: k})
    reasons = []

    def stop(e, info):
        if 2 in info["decisions"]:
            reasons.append((e.core.t, info["decisions"][2]))
        return bool(reasons) and reasons[-1][1] == R_ENV_FREE

    run(env, env.need_decision(), keep_or_wait, max_steps=80, stop=stop)
    kinds = [r for _, r in reasons]
    assert kinds[-1] == R_ENV_FREE and kinds.count(R_W_CHECK) >= 1, reasons
    checks = [t for t, r in reasons if r == R_W_CHECK]
    assert np.all(np.diff(checks) == W)
    assert not env.core.agents[2].busy and env.ctl[2].mode == DECIDE


# ------------------------------------------------- forced exit (R = 1)
def _r1_env():
    env = DecisionEnv(CoreConfig(n_requests=1), wait_steps=W)
    env.reset(seed=3)
    return env


def _until(env, choose, cond, max_steps=150):
    need, log = run(env, env.need_decision(), choose, max_steps=max_steps, stop=lambda e, info: cond(e))
    assert cond(env), "condition never reached"
    return log


def test_forced_exit_empty_carrier_then_returns_and_loads():
    env = _r1_env()
    k = request_index(env)
    env.step({0: k, 1: env.amap.wait(CARRIER), 2: env.amap.wait(PICKER)})
    _until(env, keep_or_wait, lambda e: e.ctl[0].service_wait > 0)
    # Released on its own requested cell (as the claim rule will do): only option was its own cell.
    env.cancel(0, "test")
    assert env.ctl[0].mode == FORCED_EXIT and 0 not in env.need_decision()
    exit_cell = env.ctl[0].exit_cell
    assert env.core.is_parking(exit_cell)
    _until(env, keep_or_wait, lambda e: e.ctl[0].mode == DECIDE)
    assert env.ctl[0].reason == R_FORCED_EXIT_DONE and env.core.agent_rowcol(0) == exit_cell
    assert valid(env.mask(0)) == [k, env.amap.wait(CARRIER)]

    # It may come back; with the picker it loads normally.
    def choose(e, i):
        c = e.ctl[i]
        if c.w_check:
            return c.target
        if i in (0, 2) and e.core.agents[0].carrying_shelf is None:
            return k
        return keep_or_wait(e, i)

    _until(env, choose, lambda e: e.core.agents[0].carrying_shelf is not None)


def test_forced_exit_carrier_holding_shelf_is_released_by_wrapper():
    env = _r1_env()
    k = request_index(env)
    x_cell = env.amap.index_to_rowcol[CARRIER][k]

    def choose(e, i):
        c = e.ctl[i]
        if c.w_check:
            return c.target
        if i == 0:
            m = e.mask(0)
            return k if m[k] else valid(m)[0]  # load at X, deliver, go back to X (the only empty cell)
        if i == 2 and e.core.agents[0].carrying_shelf is None:
            return k
        if i == 2 and not c.w_check:  # leave X so carrier 0 finds no picker there on its return
            return [j for j in valid(e.mask(2)) if j != k][0]
        return keep_or_wait(e, i)

    env.step({0: k, 1: env.amap.wait(CARRIER), 2: k})
    _until(env, choose, lambda e: own_state(e.core, 0).carrying == DELIVERED
           and e.ctl[0].mode == COMMITTED and e.ctl[0].service_wait > 0, max_steps=300)
    assert env.core.agent_rowcol(0) == x_cell  # waiting at X with the delivered shelf, no picker
    env.cancel(0, "test")  # only empty cell is its own cell -> forced exit while holding a shelf
    assert env.ctl[0].mode == FORCED_EXIT
    _until(env, keep_or_wait, lambda e: e.ctl[0].mode == DECIDE)
    assert env.ctl[0].reason == R_FORCED_EXIT_DONE
    assert env.core.agents[0].carrying_shelf is not None and not env.core.agents[0].busy
    assert valid(env.mask(0)) == [k]


# ------------------------------------------ long random runs: invariants
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_masked_policy_full_episode_invariants(seed):
    """Wrapper asserts (busy after a decision, no all-zero mask, no lost agents) run on every step."""
    rng = np.random.default_rng(100 + seed)
    env = DecisionEnv()
    need = env.reset(seed)
    reasons, steps, total = Counter(), 0, 0
    while True:
        for i in need:
            assert env.ctl[i].mode == DECIDE
        decisions = {i: int(rng.choice(valid(env.mask(i)))) for i in need}
        r, truncated, info, need = env.step(decisions)
        total += r
        steps += 1
        reasons.update(info["decisions"].values())
        for i, c in enumerate(env.ctl):
            if c.mode == WAIT:
                assert not env.core.agents[i].busy
        if truncated:
            break
    assert steps == 500 and need == []
    assert reasons[R_ENV_FREE] > 0 and reasons[R_WAIT_END] + reasons[R_REQUESTS_CHANGED] > 0
