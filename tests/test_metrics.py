"""Tests for the episode metrics and the heuristic hook (src/envs/metrics.py, src/agents/heuristic.py; Report §4.3)."""

import numpy as np
import pytest
from tarware.heuristic import heuristic_episode

from src.agents.heuristic import run_heuristic_episode
from src.agents.runner import run_episode
from src.agents.scripted import ScriptedPolicy
from src.envs.actions import CARRIER, DELIVERED, PICKER, REQUESTED
from src.envs.core import WarehouseCore
from src.envs.decisions import DecisionEnv
from src.envs.metrics import DecisionRecorder, EpisodeTracker, is_return_conflict
from src.envs.observations import MessageEnv
from src.envs.status import SERVICING, WAITING
from tests.policies import nearest_policy


def request_index(env, q=0):
    s = env.core.request_queue[q]
    return env.amap.index_of_cell(CARRIER, (s.y, s.x))


def keep_or_wait(env, i):
    c = env.ctl[i]
    if c.w_check:
        return c.target
    return env.amap.wait(CARRIER if i < 2 else PICKER)


def drive(env, tracker, recorder, choose, stop, max_steps=300):
    infos = []
    need = env.need_decision()
    for _ in range(max_steps):
        decisions = {i: choose(env, i) for i in need}
        recorder.before_step(decisions)
        _, truncated, info, need = env.step(decisions)
        tracker.observe(info, info["phases"])
        recorder.after_step(info)
        infos.append(info)
        if stop(env, info) or truncated:
            break
    return infos


def fresh(seed):
    env = DecisionEnv()
    env.reset(seed)
    tracker, recorder = EpisodeTracker(env.core), DecisionRecorder(env)
    tracker.reset()
    recorder.reset()
    return env, tracker, recorder


# ---------------------------------------------------------------- heuristic
def test_heuristic_hook_does_not_change_the_episode():
    core = WarehouseCore()
    infos, _, _ = heuristic_episode(core.raw, render=False, seed=3)
    plain = sum(int(i["shelf_deliveries"]) for i in infos)
    out = run_heuristic_episode(3)
    assert out["deliveries"] == plain and out["steps"] == 500
    assert out["delivery_transitions"] == out["deliveries"]
    # the instance wrappers are removed again
    assert "step" not in vars(core.raw) and "reset" not in vars(core.raw)


def test_cycle_bookkeeping_consistent():
    for out in (run_heuristic_episode(0), run_episode(MessageEnv(False),
                                                      ScriptedPolicy.from_env(MessageEnv(False), False).act, 0)):
        assert out["deliveries"] >= 10
        assert len(out["L_deliver"]) == out["deliveries"]  # every loaded shelf had a commitment start
        assert all(x > 0 for x in out["L_deliver"])
        assert len(out["L_full"]) == len(out["return_delay"])
        assert all(f > 0 and d > 0 for f, d in zip(out["L_full"], out["return_delay"]))
        assert np.mean(out["L_full"]) > np.mean(out["L_deliver"])
        assert sum(out["phase_steps"][WAITING]) == out["waiting_total"]
        assert out["waiting_carriers"] + out["waiting_picker"] == out["waiting_total"]


# ----------------------------------------------------------------- waiting
def test_waiting_counts_only_partner_absent_steps():
    """carrier 0 waits at request X for the picker, which comes late. The tracker's waiting
    count equals an independent count from positions; the step with both on X is servicing, not waiting."""
    env, tracker, recorder = fresh(6)
    k = request_index(env)
    x = env.amap.index_to_rowcol[CARRIER][k]
    arrived = {"n": 0}
    independent = [0]
    both_on_x = []

    def choose(e, i):
        c = e.ctl[i]
        if i == 0:
            return c.target if c.w_check else k
        if i == 2 and arrived["n"] >= 12 and not c.w_check:
            return k
        return keep_or_wait(e, i)

    def stop(e, info):
        a0 = e.core.agents[0]
        on_x = e.core.agent_rowcol(0) == x
        picker_on_x = e.core.agent_rowcol(2) == x
        if on_x and a0.busy and a0.path == [] and not picker_on_x:
            arrived["n"] += 1
            independent[0] += 1
        if on_x and picker_on_x and a0.carrying_shelf is None:
            both_on_x.append(info["phases"][:])
        return a0.carrying_shelf is not None

    infos = drive(env, tracker, recorder, choose, stop)
    assert env.core.agents[0].carrying_shelf is not None  # loaded in the end
    assert independent[0] >= 12
    assert tracker.phase_steps[0][WAITING] == independent[0]
    assert both_on_x and all(p[0] == SERVICING and p[2] == SERVICING for p in both_on_x)
    assert infos[-1]["phases"][0] == SERVICING  # the load step itself (servicing lasts 2 steps)


# ------------------------------------------------- duplicates, wasted travel
def test_same_step_duplicate_counts_both_and_wasted_travel_matches_release():
    env, tracker, recorder = fresh(6)
    k = request_index(env)
    decisions = {0: k, 1: k, 2: k}
    recorder.before_step(decisions)
    _, _, info, _ = env.step(decisions)
    recorder.after_step(info)
    assert (recorder.dup_num, recorder.dup_den) == (2, 2)  # same-step duplicates: both count
    infos = drive(env, tracker, recorder, nearest_policy, lambda e, i: bool(i["claim_releases"]))
    (rel,) = infos[-1]["claim_releases"]
    assert recorder.claim_releases == 1 and recorder.wasted_travel == rel["wasted_steps"] > 0


def test_commitment_to_claimed_shelf_is_a_duplicate():
    env, tracker, recorder = fresh(6)
    k = request_index(env)
    first = {0: k, 1: env.amap.wait(CARRIER), 2: k}
    recorder.before_step(first)
    env.step(first)
    assert (recorder.dup_num, recorder.dup_den) == (0, 1)

    def choose(e, i):
        if i == 1 and k in e.claims and e.mask(1)[k]:
            return k  # commit to the shelf carrier 0 has claimed
        return keep_or_wait(e, i) if i != 0 or e.ctl[0].w_check else k

    drive(env, tracker, recorder, choose, lambda e, i: bool(i["claim_releases"]))
    assert recorder.dup_den == 2 and recorder.dup_num == 1
    assert recorder.claim_releases == 1 and recorder.wasted_travel == 1  # released on the same step


def test_keep_waiting_and_waits_not_in_duplicate_denominator():
    env, tracker, recorder = fresh(0)
    drive(env, tracker, recorder, nearest_policy, lambda e, i: False, max_steps=499)
    s = recorder.summary()
    carrier_new = sum(s["decisions"][i] - s["keep_waiting"][i] - s["waits"][i] for i in range(2))
    assert 0 < s["request_choices"] < carrier_new  # dispatch and return choices are excluded too
    assert sum(s["keep_waiting"]) > 0


# ------------------------------------------------------------ return conflict
@pytest.mark.parametrize("args,expected", [
    ((DELIVERED, DELIVERED, True, False, True, True), True),
    ((DELIVERED, DELIVERED, True, False, True, False), False),  # released for another reason
    ((DELIVERED, "none", True, False, True, True), False),  # a normal unload
    ((REQUESTED, REQUESTED, True, False, False, False), False),
    ((DELIVERED, DELIVERED, False, False, True, True), False),  # was not travelling
])
def test_return_conflict_rule(args, expected):
    assert is_return_conflict(*args) is expected


def test_return_conflicts_are_real_in_an_episode():
    """Every detected conflict: the carrier still holds its delivered shelf, is idle, and its previous
    target cell now stores a different shelf."""
    env = MessageEnv(messages=False)
    pol = ScriptedPolicy.from_env(env, False)
    tracker = EpisodeTracker(env.core)
    obs, need = env.reset(0)
    tracker.reset()
    found = 0
    while True:
        prev = [(a.target, a.carrying_shelf) for a in env.core.agents[:2]]
        before = tracker.return_conflicts
        obs, _, truncated, info, need = env.step({i: pol.act(obs[i], env.mask(i)) for i in need})
        tracker.observe(info, info["phases"])
        if tracker.return_conflicts > before:
            found += 1
            stored = env.core.stored_shelf_ids()
            ok = []
            for c in range(2):
                tgt, shelf = prev[c]
                a = env.core.agents[c]
                if tgt in env.core.storage_ids and shelf is not None and a.carrying_shelf is shelf:
                    s = stored[env.core.storage_ids.index(tgt)]
                    ok.append(s > 0 and s != shelf.id and not a.busy)
            assert any(ok)
        if truncated:
            break
    assert found == tracker.return_conflicts > 0
