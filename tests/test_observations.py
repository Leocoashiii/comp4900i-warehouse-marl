"""Tests for observations and messages (src/envs/observations.py, Report §3.3)."""

import numpy as np
import pytest

from src.envs.actions import CARRIER, NONE, PICKER
from src.envs.observations import (M_CARRYING, M_MISSING, M_PHASE, M_TARGET, MSG_DIM, MessageEnv,
                                   ObsLayout)
from src.envs.status import CARRYING, PHASES, SERVICING, WAITING
from tests.policies import nearest_policy

OBS_DIM = 139


def valid(mask):
    return [int(k) for k in np.flatnonzero(mask)]


def random_choices(env, need, rng):
    return {i: int(rng.choice(valid(env.mask(i)))) for i in need}


def decode_cell(vec, grid_shape):
    """(row, col) or None from a 3-dim target encoding."""
    if vec[2] == 1.0:
        assert vec[0] == 0 and vec[1] == 0
        return None
    return int(round(vec[0] * (grid_shape[0] - 1))), int(round(vec[1] * (grid_shape[1] - 1)))


def own_fields(env, o):
    L = env.layout
    return (decode_cell(o[L["target"]], env.grid_shape),
            CARRYING[int(np.argmax(o[L["carrying"]]))], PHASES[int(np.argmax(o[L["phase"]]))])


def slot_of(env, receiver, sender):
    others = [j for j in range(env.n_agents) if j != receiver]
    return env.layout.message_slot(others.index(sender))


def run_lockstep(seed, steps, policy_seed=7):
    """Condition A, then condition B replaying A's actions (messages never change the dynamics).

    The envs run one after the other, not interleaved: TA-RWARE draws requests from the global numpy
    RNG, so two live envs stepped alternately would disturb each other's draws.
    Returns the two envs and, per step, [[obs of A agents], [obs of B agents]].
    """
    env_a = MessageEnv(messages=False)
    _, need = env_a.reset(seed)
    rng = np.random.default_rng(policy_seed)
    log_a = []  # (need, masks, decisions, all observations before the step)
    for _ in range(steps):
        decisions = random_choices(env_a, need, rng)
        log_a.append((need, [env_a.mask(i) for i in need], decisions,
                      [env_a.obs(i) for i in range(3)]))
        _, _, truncated, _, need = env_a.step(decisions)
        if truncated:
            break
    env_b = MessageEnv(messages=True)
    _, need = env_b.reset(seed)
    history = []
    for need_a, masks_a, decisions, obs_a in log_a:
        assert need == need_a
        for i, ma in zip(need, masks_a):
            assert np.array_equal(env_b.mask(i), ma)  # masks do not depend on messages
        history.append([obs_a, [env_b.obs(i) for i in range(3)]])
        _, _, truncated, _, need = env_b.step(decisions)
    return [env_a, env_b], history


# ------------------------------------------------------------------- shape
def test_layout_has_139_dims_in_both_conditions():
    L = ObsLayout()
    sizes = {k: s.stop - s.start for k, s in L.slices.items()}
    assert sizes == {"id": 3, "pos": 2, "target": 3, "carrying": 3, "phase": 4, "wait": 1,
                     "others_pos": 4, "occupied": 48, "requests": 48, "messages": 22, "time": 1}
    assert L.size == OBS_DIM and MSG_DIM == 11
    for messages in (False, True):
        env = MessageEnv(messages=messages)
        obs, need = env.reset(3)
        assert need == [0, 1, 2] and env.obs_size == OBS_DIM
        for i in range(3):
            assert obs[i].shape == (OBS_DIM,) and obs[i].dtype == np.float32
            assert np.all((obs[i] >= 0) & (obs[i] <= 1))


def test_own_and_public_blocks():
    env = MessageEnv(messages=False)
    obs, _ = env.reset(5)
    L = env.layout
    for i in range(3):
        o = obs[i]
        assert np.flatnonzero(o[L["id"]]).tolist() == [i]
        assert own_fields(env, o) == (None, NONE, "idle")  # nothing committed at reset
        assert o[L["time"]] == 0.0 and o[L["wait"]] == 0.0
        assert np.array_equal(o[L["occupied"]], ~env.core.empty_flags())
        assert np.array_equal(o[L["requests"]], env.core.request_flags())
        others = [j for j in range(3) if j != i]
        pos = o[L["others_pos"]].reshape(2, 2)
        for slot, j in enumerate(others):
            assert decode_cell([*pos[slot], 0.0], env.grid_shape) == env.core.agent_rowcol(j)


def test_condition_a_slots_always_missing():
    envs, history = run_lockstep(seed=1, steps=200)
    env_a = envs[0]
    for snapshot in history:
        for o in snapshot[0]:
            for s in range(2):
                slot = o[env_a.layout.message_slot(s)]
                assert slot[M_MISSING] == 1.0 and not slot[1:].any()


# --------------------------------------------------- hidden-field exclusion
def test_a_and_b_differ_only_in_message_slots():
    """Same actions, same states: outside the message block the observations are identical."""
    envs, history = run_lockstep(seed=2, steps=300)
    msg = envs[0].layout["messages"]
    keep = np.ones(OBS_DIM, dtype=bool)
    keep[msg] = False
    saw_message = False
    for snapshot in history:
        for oa, ob in zip(snapshot[0], snapshot[1]):
            assert np.array_equal(oa[keep], ob[keep])
            saw_message |= ob[msg][0] == 0.0
    assert saw_message


@pytest.mark.parametrize("messages", [False, True])
def test_other_agents_private_state_not_in_observation(messages):
    """Overwrite every private field of the other agents: agent i's current observation is unchanged.
    (In B, other agents' state can only arrive through messages, i.e. one step later.)"""
    env = MessageEnv(messages=messages)
    _, need = env.reset(4)
    rng = np.random.default_rng(0)
    for _ in range(40):
        _, _, _, _, need = env.step(random_choices(env, need, rng))
    for i in range(3):
        before = env.obs(i)
        saved = []
        for j in range(3):
            if j == i:
                continue
            a, c = env.core.agents[j], env.dec.ctl[j]
            saved.append((j, a.target, a.busy, list(a.path), a.req_action, a.carrying_shelf,
                          c.mode, c.target, c.w_check, env.dec.status.phases[j]))
            a.target, a.busy, a.path = 9, not a.busy, [(1, 1)] * 5
            a.carrying_shelf = env.core.raw.shelfs[0]
            c.mode, c.target, c.w_check = "committed", 3, True
            env.dec.status.phases[j] = SERVICING
        assert np.array_equal(env.obs(i), before)
        for j, tgt, busy, path, req, shelf, mode, ctarget, w, phase in saved:
            a, c = env.core.agents[j], env.dec.ctl[j]
            a.target, a.busy, a.path, a.req_action, a.carrying_shelf = tgt, busy, path, req, shelf
            c.mode, c.target, c.w_check = mode, ctarget, w
            env.dec.status.phases[j] = phase


# ---------------------------------------------------------- latency
def test_message_is_exactly_one_step_late():
    """For every step t and sender j: the slot in o_{t+1} equals (target after j's decision at t,
    carrying and phase from j's own o_t). Checked for every receiver over a whole episode."""
    env = MessageEnv(messages=True)
    _, need = env.reset(11)
    rng = np.random.default_rng(3)
    lag_differs = False
    while True:
        o_t = [env.obs(j) for j in range(3)]
        decisions = random_choices(env, need, rng)
        expected = {}
        for j in range(3):
            target, carrying, phase = own_fields(env, o_t[j])
            if j in decisions:
                role = CARRIER if j < 2 else PICKER
                k = decisions[j]
                target = None if k == env.amap.wait(role) else env.amap.index_to_rowcol[role][k]
            expected[j] = (target, carrying, phase)
        _, _, truncated, _, need = env.step(decisions)
        for i in range(3):
            o = env.obs(i)
            for j in range(3):
                if j == i:
                    continue
                slot = o[slot_of(env, i, j)]
                assert slot[M_MISSING] == 0.0
                got = (decode_cell(slot[M_TARGET], env.grid_shape),
                       CARRYING[int(np.argmax(slot[M_CARRYING]))], PHASES[int(np.argmax(slot[M_PHASE]))])
                assert got == expected[j], (env.core.t, i, j)
                lag_differs |= got[1:] != own_fields(env, env.obs(j))[1:]
        if truncated:
            break
    assert lag_differs  # the slot really lags the sender's current status


def test_first_commitment_visible_only_after_one_step():
    env = MessageEnv(messages=True)
    obs, need = env.reset(6)
    k = valid(env.mask(0))[0]
    for i in (1, 2):  # o_0: buffers cleared, nothing sent yet
        assert obs[i][slot_of(env, i, 0)][M_MISSING] == 1.0
    decisions = {i: env.amap.wait(CARRIER if i < 2 else PICKER) for i in need}
    decisions[0] = k
    env.step(decisions)
    cell = env.amap.index_to_rowcol[CARRIER][k]
    for i in (1, 2):
        slot = env.obs(i)[slot_of(env, i, 0)]
        assert decode_cell(slot[M_TARGET], env.grid_shape) == cell
        assert slot[M_PHASE][PHASES.index("idle")] == 1.0  # phase from o_0, not the new travelling


def test_reset_clears_message_buffers():
    env = MessageEnv(messages=True)
    _, need = env.reset(8)
    rng = np.random.default_rng(1)
    for _ in range(30):
        _, _, _, _, need = env.step(random_choices(env, need, rng))
    assert any(env.obs(1)[env.layout["messages"]][::MSG_DIM] == 0.0)
    obs, _ = env.reset(9)
    for i in range(3):
        slots = obs[i][env.layout["messages"]].reshape(2, MSG_DIM)
        assert np.all(slots[:, M_MISSING] == 1.0) and not slots[:, 1:].any()


def test_picker_messages_b13():
    env = MessageEnv(messages=True)
    _, need = env.reset(12)
    storage = set(env.core.storage_rowcols)
    targets = 0
    while True:
        decisions = {i: nearest_policy(env.dec, i) for i in need}
        _, _, truncated, _, need = env.step(decisions)
        slot = env.obs(0)[slot_of(env, 0, 2)]
        assert CARRYING[int(np.argmax(slot[M_CARRYING]))] == NONE
        cell = decode_cell(slot[M_TARGET], env.grid_shape)
        assert cell is None or cell in storage
        targets += cell is not None
        if truncated:
            break
    assert targets > 0


# ---------------------------------------------------------- phases
def test_phases_seen_and_waiting_matches_w_check():
    """Over an episode with the nearest policy every phase occurs, and a W-step check happens only
    after W consecutive 'waiting' observations of that agent."""
    env = MessageEnv(messages=False, wait_steps=8)
    _, need = env.reset(0)
    seen, run_len = set(), [0, 0, 0]
    while True:
        _, _, truncated, info, need = env.step({i: nearest_policy(env.dec, i) for i in need})
        seen.update(info["phases"])
        for i, reason in info["decisions"].items():
            if reason == "w_check":
                assert run_len[i] >= 7, (env.core.t, i, run_len[i])
        run_len = [r + 1 if p == WAITING else 0 for r, p in zip(run_len, info["phases"])]
        if truncated:
            break
    assert seen == set(PHASES)


def test_truncation_returns_every_agent():
    from src.envs.core import CoreConfig
    env = MessageEnv(messages=True, config=CoreConfig(horizon=30))
    _, need = env.reset(0)
    rng = np.random.default_rng(0)
    while True:
        obs, _, truncated, _, need = env.step(random_choices(env, need, rng))
        if truncated:
            assert sorted(obs) == [0, 1, 2] and need == []
            assert all(o[env.layout["time"]] == 1.0 for o in obs.values())
            break
        assert sorted(obs) == need


# ------------------------------------------------------------ reproducible
@pytest.mark.parametrize("messages", [False, True])
def test_same_seed_same_observations(messages):
    def trace():
        env = MessageEnv(messages=messages)
        obs, need = env.reset(21)
        rng = np.random.default_rng(5)
        out = [np.concatenate([obs[i] for i in need])]
        while True:
            obs, r, truncated, _, need = env.step(random_choices(env, need, rng))
            out.append(np.concatenate([obs[i] for i in sorted(obs)] + [np.array([r], np.float32)]))
            if truncated:
                return out
    a, b = trace(), trace()
    assert len(a) == len(b) == 501
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
