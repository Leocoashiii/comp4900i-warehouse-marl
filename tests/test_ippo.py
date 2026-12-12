"""Tests for IPPO rollout, update, evaluation and reproducibility on the real env (Report §3.4)."""

from dataclasses import asdict

import numpy as np
import pytest
import torch

from src.agents.ippo import (TEST_SEEDS, VALIDATION_SEEDS, IPPOConfig, IPPOTrainer, build_policy,
                             collect_episode, evaluate, load_policy, make_env, training_episode_seed)
from src.agents.macro import gae

T = 500
SEED = 100_000


class Logged:
    """Records every step of a MessageEnv: who decided (with mask), the team reward."""

    def __init__(self, env):
        self.env = env
        self.decided = {i: [] for i in range(env.n_agents)}
        self.rewards = []
        orig_step = env.step

        def step(decisions):
            t = env.core.t
            for i, a in decisions.items():
                self.decided[i].append((t, a, env.mask(i).copy()))
            out = orig_step(decisions)
            self.rewards.append(out[1])
            return out

        env.step = step


@pytest.fixture(scope="module")
def episode():
    cfg = IPPOConfig()
    env = make_env(cfg)
    log = Logged(env)
    policy = build_policy(cfg, env)
    buf = collect_episode(env, policy, SEED, cfg.gamma, torch.Generator().manual_seed(0))
    return cfg, env, log, policy, buf


def test_transitions_match_decisions_and_tile_the_episode(episode):
    cfg, env, log, _, buf = episode
    assert len(log.rewards) == T
    for i in range(env.n_agents):
        traj = buf.traj[i]
        assert [(tr.t, tr.action) for tr in traj] == [(t, a) for t, a, _ in log.decided[i]]
        assert traj[0].t == 0
        assert sum(tr.tau for tr in traj) == T  # macro-actions cover [0, T] exactly
        assert all(np.array_equal(tr.mask, m) for tr, (_, _, m) in zip(traj, log.decided[i]))


def test_masked_actions_never_taken_in_a_real_episode(episode):
    _, env, _, _, buf = episode
    for traj in buf.traj:
        for tr in traj:
            assert tr.mask[tr.action]


def test_macro_rewards_match_the_reward_log(episode):
    cfg, env, log, _, buf = episode
    total = sum(log.rewards)
    assert total > 0
    for i in range(env.n_agents):
        assert sum(tr.reward_raw for tr in buf.traj[i]) == total  # team reward, every step once
        for tr in buf.traj[i]:
            expect = sum(cfg.gamma ** j * log.rewards[tr.t + j] for j in range(tr.tau))
            assert tr.reward == pytest.approx(expect)


def test_truncation_bootstrap_uses_v_of_o_T(episode):
    cfg, env, _, policy, buf = episode
    assert env.core.t == T
    for i in range(env.n_agents):
        last = buf.traj[i][-1]
        o_T = env.obs(i)
        assert o_T[env.layout["time"]][0] == pytest.approx(1.0)
        assert last.truncated and last.t + last.tau == T
        assert last.next_value == pytest.approx(policy.value(i, o_T))
        assert not any(tr.truncated for tr in buf.traj[i][:-1])


def test_role_batches_keep_episodes_separate():
    cfg = IPPOConfig(total_steps=1000, episodes_per_update=2, eval_interval=0)
    tr = IPPOTrainer(cfg)
    bufs = tr.collect()
    batches = tr.role_batches(bufs)
    expect = []
    for buf in bufs:
        for i in range(2):  # carriers, in the same order role_batches uses
            traj = buf.traj[i]
            a, _ = gae([x.reward for x in traj], [x.value for x in traj], [x.next_value for x in traj],
                       [x.tau for x in traj], cfg.gamma, cfg.gae_lambda)
            expect.extend(a)
    assert batches["carrier"].adv.numpy() == pytest.approx(np.array(expect), abs=1e-5)


def test_training_seeds_and_budget_cap():
    assert training_episode_seed(0, 0) == 100_000
    assert training_episode_seed(3, 17) == 130_017
    assert training_episode_seed(0, 10_000) == 1_010_000  # extended seed range
    with pytest.raises(ValueError):
        training_episode_seed(0, 60_000)  # hard cap
    IPPOConfig(total_steps=30_000_000)
    with pytest.raises(ValueError):
        IPPOConfig(total_steps=30_005_000)
    with pytest.raises(ValueError):
        IPPOConfig(total_steps=1234)
    assert tuple(IPPOConfig().eval_seeds) == VALIDATION_SEEDS == tuple(range(10000, 10020))
    assert TEST_SEEDS == tuple(range(20000, 20100))


def test_conditions_differ_only_in_messages():
    a, b = IPPOConfig(messages=False), IPPOConfig(messages=True)
    da, db = asdict(a), asdict(b)
    assert {k for k in da if da[k] != db[k]} == {"messages"}
    pa, pb = build_policy(a, make_env(a)), build_policy(b, make_env(b))
    sa, sb = pa.state_dict(), pb.state_dict()
    assert sa.keys() == sb.keys()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)  # same sizes and same init for the same run seed


def _small(**kw):
    base = dict(total_steps=10_000, episodes_per_update=10, eval_seeds=(10000, 10001), eval_greedy=True)
    base.update(kw)
    return IPPOConfig(**base)


@pytest.mark.parametrize("messages", [False, True])
def test_same_run_seed_is_reproducible(messages):
    t1 = IPPOTrainer(_small(eval_interval=0, messages=messages))
    t2 = IPPOTrainer(_small(eval_interval=0, messages=messages))
    t1.train(verbose=False)
    t2.train(verbose=False)
    assert [r["train/deliveries_mean"] for r in t1.train_log] == [r["train/deliveries_mean"] for r in t2.train_log]
    s1, s2 = t1.policy.state_dict(), t2.policy.state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)


@pytest.mark.parametrize("messages", [False, True])
def test_evaluation_does_not_change_training(messages):
    """the evaluation schedule cannot change the training trajectory (B: no-message column included)."""
    with_eval = IPPOTrainer(_small(eval_interval=5000, messages=messages))
    no_eval = IPPOTrainer(_small(eval_interval=0, messages=messages))
    with_eval.train(verbose=False)
    no_eval.train(verbose=False)
    assert len(with_eval.eval_log) == 3  # steps 0, 5000, 10000
    keys = ("train/deliveries_mean", "carrier/loss", "picker/loss")
    assert [[r[k] for k in keys] for r in with_eval.train_log] == [[r[k] for k in keys] for r in no_eval.train_log]
    s1, s2 = with_eval.policy.state_dict(), no_eval.policy.state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)


def test_evaluation_sampling_seeded_by_episode_seed():
    cfg = IPPOConfig()
    env = make_env(cfg)
    policy = build_policy(cfg, env)
    a = evaluate(env, policy, [10000, 10001], greedy=False)
    b = evaluate(env, policy, [10001], greedy=False)  # order / position does not matter
    c = evaluate(env, policy, [10000, 10001], greedy=False)
    keys = ("deliveries", "decisions", "clashes", "waiting_total")
    assert [a[1][k] for k in keys] == [b[0][k] for k in keys]
    assert [[r[k] for k in keys] for r in a] == [[r[k] for k in keys] for r in c]


def test_checkpoint_round_trip(tmp_path):
    cfg = _small(total_steps=5000, eval_interval=5000)
    tr = IPPOTrainer(cfg, out_dir=str(tmp_path))
    tr.train(verbose=False)
    for name in ("config.json", "train.csv", "eval.csv", "eval_episodes.jsonl", "final.pt"):
        assert (tmp_path / name).exists()
    policy, cfg2 = load_policy(str(tmp_path / "final.pt"))
    assert cfg2 == cfg
    s1, s2 = tr.policy.state_dict(), policy.state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)
