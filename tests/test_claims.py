"""Tests for the claim rule and wasted travel in src/envs/decisions.py (Report §3.1-3.2)."""

import numpy as np
import pytest

from src.envs.actions import CARRIER, DELIVERED, NONE, PICKER, own_state
from src.envs.core import CoreConfig
from src.envs.decisions import (COMMITTED, DECIDE, FORCED_EXIT, R_CLAIM_LOST, R_ENV_FREE, WAIT,
                                DecisionEnv)
from tests.policies import nearest_policy, random_policy

W = 8


def valid(mask):
    return [int(k) for k in np.flatnonzero(mask)]


def request_index(env, q=0):
    s = env.core.request_queue[q]
    return env.amap.index_of_cell(CARRIER, (s.y, s.x))


def run(env, choose, max_steps, stop):
    """Drive env until stop(env, info) is True. Returns the list of infos."""
    infos = []
    need = env.need_decision()
    for _ in range(max_steps):
        _, truncated, info, need = env.step({i: choose(env, i) for i in need})
        infos.append(info)
        if stop(env, info) or truncated:
            break
    return infos


# ------------------------------------------------------------- both carriers on one request
def _t3_env():
    """Seed 6: both carriers and the picker commit to request 0 at reset."""
    env = DecisionEnv(wait_steps=W)
    env.reset(seed=6)
    k = request_index(env)
    env.step({0: k, 1: k, 2: k})
    return env, k


def test_t3_one_claim_loser_released_with_wasted_travel():
    env, k = _t3_env()
    infos = run(env, nearest_policy, 100, lambda e, info: bool(info["claim_releases"]))
    info = infos[-1]
    assert len(info["claims"]) == 1
    winner, claimed = info["claims"][0]
    assert claimed == k and env.claims == {k: winner}
    (rel,) = info["claim_releases"]
    loser = 1 - winner
    assert rel["agent"] == loser and rel["index"] == k
    assert rel["wasted_steps"] == env.core.t  # committed at t = 0, released now
    assert info["decisions"][loser] == R_CLAIM_LOST or loser in info["forced_exits"]
    assert not env.core.agents[loser].busy or env.ctl[loser].mode == FORCED_EXIT
    assert env.ctl[loser].lost == {k}
    if env.ctl[loser].mode == DECIDE:
        assert not env.mask(loser)[k]


def test_t3_no_deadlock_shelf_is_delivered():
    env, k = _t3_env()
    clashes = 0
    delivered = False
    need = env.need_decision()
    for _ in range(200):
        r, truncated, info, need = env.step({i: nearest_policy(env, i) for i in need})
        clashes += info["clashes"]
        if r:
            delivered = True
            break
    assert delivered, "the claimed shelf was never delivered"
    assert clashes < 30, clashes  # was 141 clashes in 150 steps without the claim rule


def test_nearest_policy_seed2_deadlock_is_gone():
    """E3 first look: this episode delivered 0 shelves with 490 clashes before the claim rule."""
    env = DecisionEnv(wait_steps=W)
    need = env.reset(seed=2)
    deliveries = clashes = 0
    while True:
        r, truncated, info, need = env.step({i: nearest_policy(env, i) for i in need})
        deliveries += r
        clashes += info["clashes"]
        if truncated:
            break
    assert deliveries >= 5 and clashes < 250, (deliveries, clashes)


# ------------------------------------------------------------------- commit to an already claimed shelf
def test_committing_to_a_claimed_shelf_releases_at_once():
    env = DecisionEnv(wait_steps=W)
    env.reset(seed=6)
    k = request_index(env)
    wait_c, wait_p = env.amap.wait(CARRIER), env.amap.wait(PICKER)
    env.step({0: k, 1: wait_c, 2: wait_p})
    keep = lambda e, i: e.ctl[i].target if e.ctl[i].w_check else (wait_c if i < 2 else wait_p)
    run(env, keep, 100, lambda e, info: bool(info["claims"]))
    assert env.claims == {k: 0}
    run(env, keep, 20, lambda e, info: 1 in e.need_decision())
    assert env.mask(1)[k]  # carrier 1 never lost X, so X is still in its mask
    pos = env.core.agent_rowcol(1)
    decisions = {i: keep(env, i) for i in env.need_decision()}
    decisions[1] = k
    _, _, info, _ = env.step(decisions)
    assert info["claim_releases"] == [{"agent": 1, "index": k, "wasted_steps": 1}]
    assert env.core.agent_rowcol(1) == pos and not env.core.agents[1].busy
    assert env.ctl[1].lost == {k}
    assert env.ctl[1].mode == FORCED_EXIT or not env.mask(1)[k]


# ------------------------------------------------------------------- standing on a shelf that becomes requested
def test_standing_on_newly_requested_cell_is_not_a_claim():
    """Carrier returns its shelf to X while X's shelf is (made) requested: no claim, not stuck,
    and it can load X normally afterwards."""
    env = DecisionEnv(CoreConfig(n_requests=1), wait_steps=W)
    env.reset(seed=3)
    k = request_index(env)
    x = env.amap.index_to_rowcol[CARRIER][k]
    raw = env.core.raw

    def choose(e, i):
        c = e.ctl[i]
        if c.w_check:
            return c.target
        if i == 0:
            m = e.mask(0)
            return k if m[k] else valid(m)[0]
        if i == 2:
            return k if e.mask(2)[k] else e.amap.wait(PICKER)
        return e.amap.wait(CARRIER)

    env.step({0: k, 1: env.amap.wait(CARRIER), 2: k})
    # load X, deliver, and come back to X (the only empty cell) to return the shelf
    run(env, choose, 300, lambda e, info: own_state(e.core, 0).carrying == DELIVERED
        and e.ctl[0].mode == COMMITTED and e.core.agent_rowcol(0) == x)
    shelf = raw.agents[0].carrying_shelf
    raw.request_queue[0] = shelf  # the returned shelf becomes the request (as a new draw could)
    claims = []
    infos = run(env, choose, 100, lambda e, info: claims.extend(info["claims"]) or
                own_state(e.core, 0).carrying == NONE)
    unload_info = infos[-1]
    assert claims == [] and env.claims == {}  # standing on X without the commitment: no claim
    assert env.core.request_flags()[k]  # X's shelf is stored and requested
    assert 0 in unload_info["forced_exits"]  # own cell masked, no wait on a rack cell -> forced exit
    infos = run(env, choose, 200, lambda e, info: e.core.agents[0].carrying_shelf is not None)
    assert env.core.agents[0].carrying_shelf is shelf
    assert any(c == (0, k) for info in infos for c in info["claims"])  # a real claim this time


# --------------------------------------------------------- abandoned claim
def test_claimant_switching_target_at_w_check_drops_the_claim():
    env = DecisionEnv(wait_steps=W)
    env.reset(seed=6)
    k, k2 = request_index(env, 0), request_index(env, 1)
    wait_c, wait_p = env.amap.wait(CARRIER), env.amap.wait(PICKER)
    env.step({0: k, 1: wait_c, 2: wait_p})
    keep = lambda e, i: e.ctl[i].target if e.ctl[i].w_check else (wait_c if i < 2 else wait_p)
    run(env, keep, 100, lambda e, info: e.ctl[0].w_check)
    assert env.claims == {k: 0}
    decisions = {i: keep(env, i) for i in env.need_decision()}
    decisions[0] = k2
    _, _, info, _ = env.step(decisions)
    assert info["claims_abandoned"] == [(0, k)] and k not in env.claims


# ------------------------------------------------------------- invariants
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("policy", ["random", "nearest"])
def test_full_episodes_claim_invariants(seed, policy):
    """Wrapper asserts run every step: nobody but the claimant stays committed to a claimed shelf."""
    rng = np.random.default_rng(seed)
    env = DecisionEnv(wait_steps=W)
    need = env.reset(seed)
    n_releases = 0
    while True:
        pick = random_policy if policy == "random" else nearest_policy
        r, truncated, info, need = env.step({i: pick(env, i, rng) for i in need})
        for rel in info["claim_releases"]:
            n_releases += 1
            assert rel["wasted_steps"] >= 1
        for k, j in env.claims.items():
            assert env.core.request_flags()[k] and env.ctl[j].target == k
        for c in env.ctl[:env.n_carriers]:
            assert all(env.core.request_flags()[k] for k in c.lost)  # lost-claim memory only while requested
        if truncated:
            break
