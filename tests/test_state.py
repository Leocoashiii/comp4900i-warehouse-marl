"""Tests for the global state of the centralized MAPPO critic (src/envs/state.py, Report §3.4)."""

import numpy as np

from src.agents.scripted import ScriptedPolicy
from src.envs.observations import MessageEnv
from src.envs.state import AGENT_DIM, StateLayout, build_state, obs_without_messages, state_layout

STATE_DIM = 139
OWN_FIELDS = ("pos", "target", "carrying", "phase", "wait")


def run_scripted_a(messages: bool, seed: int, steps: int = 500):
    """Scripted-A (ignores messages) in env A or B; per step: states and observations of every agent.
    Envs are run one after the other (shared global numpy RNG)."""
    env = MessageEnv(messages=messages)
    pol = ScriptedPolicy.from_env(env, use_messages=False)
    _, need = env.reset(seed)
    log = []
    for _ in range(steps):
        log.append(([build_state(env, i) for i in range(3)], [env.obs(i) for i in range(3)]))
        _, _, truncated, _, need = env.step({i: pol.act(env.obs(i), env.mask(i)) for i in need})
        if truncated:
            log.append(([build_state(env, i) for i in range(3)], [env.obs(i) for i in range(3)]))
            break
    return env, log


def test_layout_is_139_dims():
    L = StateLayout()
    sizes = {k: s.stop - s.start for k, s in L.slices.items()}
    assert sizes == {"id": 3, "agents": 3 * AGENT_DIM, "occupied": 48, "requests": 48, "time": 1}
    assert AGENT_DIM == 13 and L.size == STATE_DIM
    env = MessageEnv(messages=True)
    assert state_layout(env).size == env.obs_size == STATE_DIM  # same critic size as IPPO


def test_state_is_the_union_of_own_views_and_public_info():
    """Agent j's block equals the own blocks of obs(j); the public blocks equal every observation's."""
    env, log = run_scripted_a(messages=True, seed=11)
    L, O = state_layout(env), env.layout
    assert len(log) == 501  # whole episode, truncation step included
    for states, obs in log:
        for i, s in enumerate(states):
            assert s.dtype == np.float32 and s.shape == (STATE_DIM,)
            assert np.all((s >= 0) & (s <= 1))
            assert np.flatnonzero(s[L["id"]]).tolist() == [i]
            for j in range(3):
                for f in OWN_FIELDS:
                    assert np.array_equal(s[L.agent_field(j, f)], obs[j][O[f]]), (j, f)
            for block in ("occupied", "requests", "time"):
                assert np.array_equal(s[L[block]], obs[i][O[block]])
            # states of different agents differ only in the id block
            rest = np.ones(STATE_DIM, dtype=bool)
            rest[L["id"]] = False
            assert np.array_equal(s[rest], states[0][rest])


def test_state_carries_the_message_content_of_every_agent():
    """the critic sees the targets, carrying and phases of all agents (what messages carry)."""
    env, log = run_scripted_a(messages=True, seed=4)
    L = state_layout(env)
    targets_seen = set()
    for states, _ in log:
        for j in range(3):
            if states[0][L.agent_field(j, "target")][2] == 0.0:
                targets_seen.add(j)
    assert targets_seen == {0, 1, 2}


def test_state_identical_in_a_and_b():
    """Same actions -> same env states: the critic input is identical in A and B, the observations are not."""
    _, log_a = run_scripted_a(messages=False, seed=7, steps=300)
    env_b, log_b = run_scripted_a(messages=True, seed=7, steps=300)
    assert len(log_a) == len(log_b)
    obs_differ = False
    for (sa, oa), (sb, ob) in zip(log_a, log_b):
        for i in range(3):
            assert np.array_equal(sa[i], sb[i])
            assert np.array_equal(obs_without_messages(oa[i], env_b.layout), obs_without_messages(ob[i], env_b.layout))
            obs_differ |= not np.array_equal(oa[i], ob[i])
    assert obs_differ  # B's message slots are filled


def test_state_reads_no_message_buffer():
    """Changing what agents have received changes the observations but never the state."""
    env = MessageEnv(messages=True)
    pol = ScriptedPolicy.from_env(env, use_messages=True)
    _, need = env.reset(3)
    for _ in range(60):
        _, _, _, _, need = env.step({i: pol.act(env.obs(i), env.mask(i)) for i in need})
    before_s = [build_state(env, i) for i in range(3)]
    before_o = [env.obs(i) for i in range(3)]
    inbox = env.inbox
    env.inbox = [None] * 3  # every slot missing
    after_s = [build_state(env, i) for i in range(3)]
    after_o = [env.obs(i) for i in range(3)]
    env.inbox = inbox
    for i in range(3):
        assert np.array_equal(before_s[i], after_s[i])
    assert any(not np.array_equal(a, b) for a, b in zip(before_o, after_o))
