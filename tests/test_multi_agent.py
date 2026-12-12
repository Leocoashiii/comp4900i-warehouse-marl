"""Tests for more agents (S1 = 2 carriers + 2 pickers, S2 = 3 carriers + 2 pickers; Report §4.1): observation size,
picker zones, the scripted picker's zone rule, the claim rule with three carriers, waiting fractions, full episodes."""

import numpy as np
import pytest

from src.agents.runner import run_episode
from src.agents.scripted import ScriptedPolicy, picker_zones
from src.envs.actions import CARRIER, NONE, PICKER
from src.envs.core import CoreConfig, WarehouseCore
from src.envs.decisions import DECIDE, FORCED_EXIT, DecisionEnv
from src.envs.observations import (Message, MessageEnv, PublicView, SelfView, build_obs,
                                   encode_message)
from tests.policies import nearest_policy

S1 = CoreConfig(n_carriers=2, n_pickers=2, n_requests=2)
S2 = CoreConfig(n_carriers=3, n_pickers=2, n_requests=2)


@pytest.fixture(scope="module")
def env_s1():
    return MessageEnv(messages=True, config=S1)


def make_obs(env, me, pos, positions, requests=(), empty=(), messages=None, carrying=NONE, phase="idle"):
    """Hand-built observation for any number of agents. positions: {agent: cell}."""
    n_s, n = env.core.n_storage, env.n_agents
    req = np.zeros(n_s, bool)
    req[list(requests)] = True
    occ = np.ones(n_s, bool)
    occ[list(empty)] = False
    allpos = tuple(pos if j == me else positions[j] for j in range(n))
    pub = PublicView(positions=allpos, occupied=occ, requests=req, time_frac=0.1)
    me_view = SelfView(index=me, rowcol=pos, target=None, carrying=carrying, phase=phase, wait_active=False)
    messages = messages or {}
    slots = np.stack([encode_message(messages.get(j), env.grid_shape) for j in range(n) if j != me])
    return build_obs(me_view, pub, slots, env.layout, env.grid_shape)


def picker_mask(env, valid=()):
    m = np.zeros(env.amap.n_actions(PICKER), bool)
    m[list(valid)] = True
    m[env.amap.wait(PICKER)] = True
    return m


def idx(env, rowcol):
    return env.amap.index_of_cell(PICKER, rowcol)


# ----------------------------------------------------------------- layout
@pytest.mark.parametrize("config,size", [(CoreConfig(), 139), (S1, 153), (S2, 167)])
def test_observation_size(config, size):
    # 139 + per extra agent: id 1 + other position 2 + message slot 11
    assert MessageEnv(messages=True, config=config).layout.size == size
    assert MessageEnv(messages=False, config=config).layout.size == size


def test_zones_one_picker_is_every_storage_cell():
    core = WarehouseCore(CoreConfig())
    assert picker_zones(core) == {2: core.storage_rowcol_set}


@pytest.mark.parametrize("config", [S1, S2])
def test_zones_two_pickers_follow_the_heuristic_split(config):
    core = WarehouseCore(config)
    zones = picker_zones(core)
    n_c = config.n_carriers
    assert sorted(zones) == [n_c, n_c + 1]
    assert {c for _, c in zones[n_c]} == {2, 3, 6, 7} and len(zones[n_c]) == 32
    assert {c for _, c in zones[n_c + 1]} == {10, 11} and len(zones[n_c + 1]) == 16
    assert zones[n_c] | zones[n_c + 1] == core.storage_rowcol_set


# ----------------------------------------------------- zone rule
# S1: agents 0, 1 carriers; 2 = picker of zone cols 2-7; 3 = picker of zone cols 10-11.
LEFT, RIGHT = (5, 3), (5, 10)  # storage cells in zone 2 and zone 3


@pytest.mark.parametrize("messages", [False, True])
def test_picker_takes_only_in_zone_request(env_s1, messages):
    pol = ScriptedPolicy.from_env(env_s1, messages)
    ks = [idx(env_s1, LEFT), idx(env_s1, RIGHT)]
    # both carriers sit right next to the RIGHT cell, so the plain no-message rule would pick RIGHT for both pickers
    pos = {0: (5, 9), 1: (6, 9), 2: (1, 4), 3: (1, 12)}
    o2 = make_obs(env_s1, 2, pos[2], pos, requests=ks)
    o3 = make_obs(env_s1, 3, pos[3], pos, requests=ks)
    assert pol.act(o2, picker_mask(env_s1, ks)) == idx(env_s1, LEFT)
    assert pol.act(o3, picker_mask(env_s1, ks)) == idx(env_s1, RIGHT)


def test_picker_waits_without_in_zone_candidate(env_s1):
    pol = ScriptedPolicy.from_env(env_s1, False)
    k = idx(env_s1, RIGHT)
    pos = {0: (5, 9), 1: (6, 9), 2: (1, 4), 3: (1, 12)}
    o2 = make_obs(env_s1, 2, pos[2], pos, requests=[k])
    assert pol.act(o2, picker_mask(env_s1, [k])) == env_s1.amap.wait(PICKER)


def test_picker_b_ignores_out_of_zone_announcement(env_s1):
    pol = ScriptedPolicy.from_env(env_s1, True)
    kl, kr = idx(env_s1, LEFT), idx(env_s1, RIGHT)
    pos = {0: (1, 5), 1: (12, 12), 2: (1, 4), 3: (1, 12)}
    # carrier 0 (nearest to picker 2) announces RIGHT; carrier 1 announces LEFT
    msgs = {0: Message(target=RIGHT, carrying=NONE, phase="travelling"),
            1: Message(target=LEFT, carrying=NONE, phase="travelling")}
    o2 = make_obs(env_s1, 2, pos[2], pos, requests=[kl, kr], messages=msgs)
    assert pol.act(o2, picker_mask(env_s1, [kl, kr])) == kl
    o3 = make_obs(env_s1, 3, pos[3], pos, requests=[kl, kr], messages=msgs)
    assert pol.act(o3, picker_mask(env_s1, [kl, kr])) == kr


# ------------------------------------------- claim rule with 3 carriers
def test_three_carriers_one_claim_two_releases():
    env = DecisionEnv(config=S2, wait_steps=8)
    for seed in range(40):
        need = env.reset(seed=seed)
        s = env.core.request_queue[0]
        k = env.amap.index_of_cell(CARRIER, (s.y, s.x))
        if sorted(need) != list(range(5)) or not all(env.mask(i)[k] for i in range(3)):
            continue
        decisions = {i: k for i in range(3)}
        decisions.update({i: env.amap.wait(PICKER) for i in (3, 4)})
        _, _, _, need = env.step(decisions)
        for _ in range(100):
            _, trunc, info, need = env.step({i: nearest_policy(env, i) for i in need})
            if info["claim_releases"]:
                break
        if not info["claim_releases"]:
            continue
        (winner, claimed), = info["claims"]
        assert claimed == k
        released = sorted(r["agent"] for r in info["claim_releases"])
        assert released == sorted(set(range(3)) - {winner})  # every other carrier, same step
        for i in released:
            assert env.ctl[i].lost == {k}
            assert env.ctl[i].mode in (DECIDE, FORCED_EXIT)
        return
    pytest.fail("no seed produced a three-way commitment")


# ----------------------------------------------------- full episodes
@pytest.mark.parametrize("config", [S1, S2, CoreConfig(n_carriers=3, n_pickers=2, n_requests=3)])
@pytest.mark.parametrize("messages", [False, True])
def test_scripted_episode_runs_and_fractions(config, messages):
    env = MessageEnv(messages=messages, config=config, wait_steps=8)
    rec = run_episode(env, ScriptedPolicy.from_env(env, messages).act, 30005)
    T, n_c, n_p = rec["steps"], config.n_carriers, config.n_pickers
    assert T == 500 and len(rec["decisions"]) == n_c + n_p
    assert rec["waiting_fraction_carriers"] == pytest.approx(rec["waiting_carriers"] / (n_c * T))
    assert rec["waiting_fraction_pickers"] == pytest.approx(rec["waiting_picker"] / (n_p * T))
    assert 0 <= rec["waiting_fraction_carriers"] <= 1 and 0 <= rec["waiting_fraction_pickers"] <= 1
