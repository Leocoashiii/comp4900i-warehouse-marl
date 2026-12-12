"""Tests for the scripted references (src/agents/scripted.py, Report §3.4): rules, obs-only inputs, full episodes."""

import numpy as np
import pytest

from src.agents.runner import run_episode
from src.agents.scripted import ScriptedPolicy
from src.envs.actions import CARRIER, DELIVERED, NONE, PICKER, REQUESTED
from src.envs.core import WarehouseCore
from src.envs.decisions import DecisionEnv
from src.envs.observations import (Message, MessageEnv, PublicView, SelfView, build_obs,
                                   encode_message)


@pytest.fixture(scope="module")
def env():
    return MessageEnv(messages=True)


def make_obs(env, me, pos, positions, carrying=NONE, phase="idle", target=None,
             requests=(), empty=(), messages=None):
    """Hand-built observation. positions: {agent: cell}; requests/empty: storage indices."""
    n_s = env.core.n_storage
    req = np.zeros(n_s, bool)
    req[list(requests)] = True
    occ = np.ones(n_s, bool)
    occ[list(empty)] = False
    allpos = tuple(positions.get(j, pos) if j != me else pos for j in range(3))
    pub = PublicView(positions=allpos, occupied=occ, requests=req, time_frac=0.1)
    me_view = SelfView(index=me, rowcol=pos, target=target, carrying=carrying, phase=phase,
                       wait_active=False)
    messages = messages or {}
    slots = np.stack([encode_message(messages.get(j), env.grid_shape) for j in range(3) if j != me])
    return build_obs(me_view, pub, slots, env.layout, env.grid_shape)


def carrier_mask(env, valid=(), wait=True):
    m = np.zeros(env.amap.n_actions(CARRIER), bool)
    m[list(valid)] = True
    m[env.amap.wait(CARRIER)] = wait
    return m


def picker_mask(env, valid=()):
    m = np.zeros(env.amap.n_actions(PICKER), bool)
    m[list(valid)] = True
    m[env.amap.wait(PICKER)] = True
    return m


def cell(env, k, role=CARRIER):
    return env.amap.index_to_rowcol[role][k]


# storage index 7 = (9, 2), index 0 = (2, 2): the carrier at (10, 2) is 1 step from 7, 8 from 0
NEAR, FAR, HERE = 7, 0, (10, 2)


# ------------------------------------------------------------------ carriers
def test_carrier_a_takes_nearest_request(env):
    pol = ScriptedPolicy.from_env(env, use_messages=False)
    o = make_obs(env, 0, HERE, {1: (14, 13), 2: (0, 13)}, requests=[NEAR, FAR])
    assert pol.act(o, carrier_mask(env, [NEAR, FAR])) == NEAR


def test_carrier_b_skips_request_announced_by_other_carrier(env):
    msgs = {1: Message(target=cell(env, NEAR), carrying=NONE, phase="travelling")}
    o = make_obs(env, 0, HERE, {1: (14, 13), 2: (0, 13)}, requests=[NEAR, FAR], messages=msgs)
    mask = carrier_mask(env, [NEAR, FAR])
    assert ScriptedPolicy.from_env(env, True).act(o, mask) == FAR
    assert ScriptedPolicy.from_env(env, False).act(o, mask) == NEAR  # A ignores message slots


def test_carrier_b_picker_message_is_not_a_claim(env):
    msgs = {2: Message(target=cell(env, NEAR, PICKER), carrying=NONE, phase="travelling")}
    o = make_obs(env, 0, HERE, {1: (14, 13), 2: (0, 13)}, requests=[NEAR, FAR], messages=msgs)
    assert ScriptedPolicy.from_env(env, True).act(o, carrier_mask(env, [NEAR, FAR])) == NEAR


def test_carrier_b_all_claimed(env):
    msgs = {1: Message(target=cell(env, NEAR), carrying=NONE, phase="travelling")}
    o = make_obs(env, 0, HERE, {1: (14, 13), 2: (0, 13)}, requests=[NEAR], messages=msgs)
    pol = ScriptedPolicy.from_env(env, True)
    assert pol.act(o, carrier_mask(env, [NEAR], wait=True)) == env.amap.wait(CARRIER)
    assert pol.act(o, carrier_mask(env, [NEAR], wait=False)) == NEAR  # no wait off a parking cell


def test_carrier_no_request_waits(env):
    o = make_obs(env, 0, HERE, {1: (14, 13), 2: (0, 13)})
    for m in (False, True):
        assert ScriptedPolicy.from_env(env, m).act(o, carrier_mask(env, [])) == env.amap.wait(CARRIER)


def test_carrier_holding_shelf(env):
    dispatch = list(range(48, 54))
    o = make_obs(env, 0, (13, 7), {1: (0, 0), 2: (0, 13)}, carrying=REQUESTED)
    k = ScriptedPolicy.from_env(env, True).act(o, carrier_mask(env, dispatch, wait=False))
    assert cell(env, k) == (14, 7)
    o = make_obs(env, 0, HERE, {1: (0, 0), 2: (0, 13)}, carrying=DELIVERED, empty=[NEAR, FAR])
    for m in (False, True):  # same return rule in A and B
        assert ScriptedPolicy.from_env(env, m).act(o, carrier_mask(env, [NEAR, FAR], False)) == NEAR


def test_carrier_keeps_waiting_at_w_check(env):
    here = cell(env, FAR)
    o = make_obs(env, 0, here, {1: (0, 0), 2: (0, 13)}, phase="waiting", target=here,
                 requests=[FAR, NEAR])
    assert ScriptedPolicy.from_env(env, True).act(o, carrier_mask(env, [FAR, NEAR], False)) == FAR


# ------------------------------------------------------------------- picker
def test_picker_a_goes_to_candidate_closest_to_any_carrier(env):
    o = make_obs(env, 2, (0, 13), {0: (2, 1), 1: (14, 13)}, requests=[NEAR, FAR])
    assert ScriptedPolicy.from_env(env, False).act(o, picker_mask(env, [NEAR, FAR])) == FAR


def test_picker_b_follows_nearest_announcing_carrier(env):
    # carrier 0 (near the picker) announces NEAR while travelling; carrier 1 is idle-phase
    msgs = {0: Message(target=cell(env, NEAR), carrying=NONE, phase="travelling"),
            1: Message(target=cell(env, FAR), carrying=NONE, phase="idle")}
    o = make_obs(env, 2, (9, 4), {0: (12, 4), 1: (2, 1)}, requests=[NEAR, FAR], messages=msgs)
    mask = picker_mask(env, [NEAR, FAR])
    assert ScriptedPolicy.from_env(env, True).act(o, mask) == NEAR
    assert ScriptedPolicy.from_env(env, False).act(o, mask) == FAR  # A: closest to any carrier


def test_picker_b_falls_back_when_no_valid_announcement(env):
    msgs = {0: Message(target=(14, 6), carrying=REQUESTED, phase="travelling")}  # dispatch: not storage
    o = make_obs(env, 2, (9, 4), {0: (12, 4), 1: (2, 1)}, requests=[NEAR, FAR], messages=msgs)
    mask = picker_mask(env, [NEAR, FAR])
    assert ScriptedPolicy.from_env(env, True).act(o, mask) == ScriptedPolicy.from_env(env, False).act(o, mask)


def test_picker_waits_when_best_cell_is_its_own(env):
    here = cell(env, FAR)
    o = make_obs(env, 2, here, {0: (2, 1), 1: (14, 13)}, requests=[NEAR, FAR])
    m = picker_mask(env, [NEAR])  # own cell masked
    assert ScriptedPolicy.from_env(env, False).act(o, m) == env.amap.wait(PICKER)


# ------------------------------------------------------------ information
def test_policy_holds_no_env_state(env):
    pol = ScriptedPolicy.from_env(env, True)
    forbidden = (MessageEnv, DecisionEnv, WarehouseCore)
    stack = [pol]
    seen = set()
    while stack:
        x = stack.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        assert not isinstance(x, forbidden), type(x)
        if hasattr(x, "__dict__"):
            stack.extend(vars(x).values())
        elif isinstance(x, dict):
            stack.extend(x.values())
        elif isinstance(x, (list, tuple)):
            stack.extend(x)


def test_action_depends_only_on_obs_and_mask():
    """Two different hidden states that give identical (obs, mask) give the same action, and calling
    the policy twice gives the same action (no hidden memory)."""
    env = MessageEnv(messages=True)
    pol = ScriptedPolicy.from_env(env, True)
    obs, need = env.reset(30000)
    for _ in range(300):
        decisions = {}
        for i in need:
            o, m = obs[i].copy(), env.mask(i).copy()
            a = pol.act(o, m)
            assert pol.act(o, m) == a
            env.dec.ctl[1 - i if i < 2 else 0].committed_at += 7  # unrelated hidden change
            assert pol.act(o, m) == a
            decisions[i] = a
        obs, _, truncated, _, need = env.step(decisions)
        if truncated:
            break


# --------------------------------------------------------------- episodes
@pytest.mark.parametrize("messages", [False, True])
def test_full_episode_delivers(messages):
    env = MessageEnv(messages=messages)
    pol = ScriptedPolicy.from_env(env, messages)
    out = run_episode(env, pol.act, 30001)
    assert out["deliveries"] >= 5
    assert out["delivery_transitions"] == out["deliveries"]
    assert all(sum(v[i] for v in out["phase_steps"].values()) == 500 for i in range(3))


@pytest.mark.parametrize("messages", [False, True])
def test_scripted_reproducible(messages):
    def go():
        env = MessageEnv(messages=messages)
        return run_episode(env, ScriptedPolicy.from_env(env, messages).act, 30002)
    a, b = go(), go()
    for k in ("deliveries", "L_deliver", "waiting_total", "decisions", "duplicate_choices", "clashes"):
        assert a[k] == b[k]
