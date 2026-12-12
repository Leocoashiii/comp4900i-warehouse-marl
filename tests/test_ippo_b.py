"""Tests for IPPO condition B (Report §3.3-3.4, §4.2): messages reach the learner, A and B differ only in the
channel, the masked-message evaluation and the training-budget rule."""

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from src.agents.budget import EARLY_WINDOW, LATE_WINDOW, budget_decision
from src.agents.ippo import IPPOConfig, IPPOTrainer, build_policy, collect_episode, evaluate, make_env
from src.envs.observations import M_MISSING, MSG_DIM

SEED = 100_000


def slots(env, o):
    return o[env.layout["messages"]].reshape(-1, MSG_DIM)


def run(messages: bool):
    cfg = IPPOConfig(messages=messages)
    env = make_env(cfg)
    policy = build_policy(cfg, env)
    buf = collect_episode(env, policy, SEED, cfg.gamma, torch.Generator().manual_seed(0))
    decisions = sorted((tr.t, i, tr) for i, traj in enumerate(buf.traj) for tr in traj)
    return env, decisions


@pytest.fixture(scope="module")
def runs():
    return run(False), run(True)


def test_condition_b_learner_sees_messages(runs):
    (env_a, dec_a), (env_b, dec_b) = runs
    missing = np.zeros(MSG_DIM, np.float32)
    missing[M_MISSING] = 1.0
    # A: every stored observation has only missing slots with zero payload
    assert all((slots(env_a, tr.obs) == missing).all() for _, _, tr in dec_a)
    # B: t = 0 is all missing; later decisions carry real messages
    for t, _, tr in dec_b:
        s = slots(env_b, tr.obs)
        if t == 0:
            assert (s == missing).all()
        else:
            assert (s[:, M_MISSING] == 0).all()  # every other agent sent a message on the previous step
            assert (s[:, 4:].sum(axis=1) == 2).all()  # one-hot carrying + one-hot phase


def test_a_and_b_differ_only_in_the_channel(runs):
    """Same run seed, episode seed and sampling seed: identical until messages first differ."""
    (env_a, dec_a), (env_b, dec_b) = runs
    msg = env_a.layout["messages"]
    keep = np.ones(env_a.obs_size, bool)
    keep[msg] = False
    first_diff = None
    for (ta, ia, a), (tb, ib, b) in zip(dec_a, dec_b):
        assert (ta, ia) == (tb, ib)
        assert np.array_equal(a.obs[keep], b.obs[keep])  # env state and own/public blocks identical
        assert np.array_equal(a.mask, b.mask)
        if not np.array_equal(a.obs, b.obs):
            first_diff = ta
            break
        assert a.action == b.action and a.logp == pytest.approx(b.logp) and a.value == pytest.approx(b.value)
    assert first_diff is not None and first_diff >= 1  # o_0 identical; the channel shows up from t = 1


class Spy:
    """Wraps a policy and records every observation it is given."""

    def __init__(self, policy):
        self.policy, self.seen = policy, []

    def act(self, i, o, m, gen, greedy=False):
        self.seen.append(o.copy())
        return self.policy.act(i, o, m, gen, greedy=greedy)


def test_masked_message_evaluation():
    tb = IPPOTrainer(IPPOConfig(messages=True, total_steps=5000, eval_seeds=(10000,)))
    assert tb.nomsg_env is not None and not tb.nomsg_env.messages and tb.eval_env.messages
    spy = Spy(tb.policy)
    evaluate(tb.nomsg_env, spy, [10000], greedy=False)
    env = tb.nomsg_env
    assert spy.seen and all((slots(env, o)[:, M_MISSING] == 1).all() and slots(env, o)[:, 1:].sum() == 0
                            for o in spy.seen)
    row_b = tb.run_eval()
    ta = IPPOTrainer(IPPOConfig(messages=False, total_steps=5000, eval_seeds=(10000,)))
    row_a = ta.run_eval()
    assert "sample_nomsg/deliveries_mean" in row_b and ta.nomsg_env is None
    assert not any(k.startswith("sample_nomsg/") for k in row_a)
    for row in (row_a, row_b):  # shelf-return check columns
        assert "sample/return_delay_mean" in row and "sample/unreturned_at_T" in row


def curve(early, late, fill=0.0):
    """A full 0..2M curve (every 10^5) with the budget-rule windows set to the given 3 values (or one value for all 3)."""
    early = early if isinstance(early, tuple) else (early,) * 3
    late = late if isinstance(late, tuple) else (late,) * 3
    c = {s: fill for s in range(0, 2_000_001, 100_000)}
    c.update(dict(zip(EARLY_WINDOW, early)))
    c.update(dict(zip(LATE_WINDOW, late)))
    return c


def test_budget_rule_window_boundaries():
    assert EARLY_WINDOW == (800_000, 900_000, 1_000_000) and LATE_WINDOW == (1_800_000, 1_900_000, 2_000_000)
    assert budget_decision({"A": curve(7.0, 7.5), "B": curve(8.0, 8.5)})["budget"] == 1_000_000  # exactly 0.5
    # float noise: window means 7.15 and 7.65 (gap exactly 0.5 after rounding) keep 10^6
    noisy = curve((7.05, 7.15, 7.25), (7.65, 7.55, 7.75))
    assert budget_decision({"A": noisy, "B": curve(8.0, 8.0)})["budget"] == 1_000_000
    assert budget_decision({"A": curve(7.0, 7.51), "B": curve(8.0, 8.0)})["budget"] == 2_000_000
    assert budget_decision({"A": curve(7.0, 7.0), "B": curve(8.0, 8.6)})["budget"] == 2_000_000  # either one
    assert budget_decision({"A": curve(7.0, 6.0), "B": curve(8.0, 7.0)})["budget"] == 1_000_000  # decline
    d = budget_decision({"A": curve((7.0, 7.3, 7.6), (7.9, 8.0, 8.1)), "B": curve(8.0, 8.0)})
    assert d["windows"]["A"] == {"early": pytest.approx(7.3), "late": pytest.approx(8.0)}
    assert d["gaps"] == {"A": pytest.approx(0.7), "B": 0.0} and d["extend"]


def test_budget_rule_uses_windows_not_single_points():
    # a lucky last point alone (single-point gap 1.4) does not extend when the windows differ by only 0.3
    spike = curve((7.0, 7.0, 7.0), (7.0, 7.0, 8.4))
    assert spike[2_000_000] - spike[1_000_000] > 0.5
    assert budget_decision({"A": spike, "B": curve(8.0, 8.0)})["budget"] == 1_000_000
    # a low last point alone does not hide a window gain of 0.6
    dip = curve((7.0, 7.0, 7.0), (7.9, 7.9, 7.0))
    assert dip[2_000_000] - dip[1_000_000] <= 0.5
    assert budget_decision({"A": dip, "B": curve(8.0, 8.0)})["budget"] == 2_000_000
    # points outside the windows do not matter
    assert budget_decision({"A": curve(7.0, 7.0, fill=99.0), "B": curve(8.0, 8.0, fill=-5.0)})["budget"] == 1_000_000


@pytest.mark.parametrize("drop", [800_000, 900_000, 1_000_000, 1_800_000, 1_900_000, 2_000_000])
def test_budget_rule_needs_all_six_points(drop):
    c = curve(7.0, 7.0)
    del c[drop]
    with pytest.raises(ValueError):
        budget_decision({"A": c, "B": curve(8.0, 8.0)})
    with pytest.raises(ValueError):
        budget_decision({"A": curve(8.0, 8.0), "B": c})


def test_budget_check_script(tmp_path):
    paths = []
    for name, c in (("A", curve(7.0, 7.6)), ("B", curve(8.0, 8.0))):
        p = tmp_path / f"{name}.csv"
        rows = ["steps,episodes,sample/deliveries_mean"] + [f"{s},{s // 500},{v}" for s, v in sorted(c.items())]
        p.write_text("\n".join(rows) + "\n")
        paths.append(str(p))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, os.path.join(root, "scripts", "budget_check.py"), *paths],
                         capture_output=True, text=True, check=True).stdout
    assert "A: late window" in out and "+0.600" in out
    assert "main runs use 2,000,000 steps" in out
