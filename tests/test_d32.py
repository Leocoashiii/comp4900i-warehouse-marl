"""Tests for the E1 critic input and the long-training schedule and seeds (Report §4.5-4.6); defaults unchanged."""

import importlib.util
import os
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from src.agents.ippo import (EPISODES_PER_RUN_SEED, MAX_EPISODES_PER_RUN, TEST_SEEDS, VALIDATION_SEEDS, IPPOConfig,
                             IPPOTrainer, build_policy, collect_episode, load_policy, make_critic_input, make_env,
                             training_episode_seed)
from src.envs.observations import MessageEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_SEEDS = (0, 1, 2, 3, 4, 99)  # main / MAPPO / E1 / E2 run seeds and the tuning-sweep seed
TINY = dict(eval_seeds=(10000,), eval_greedy=False)


# ------------------------------------------------------------------ extended training seeds
@pytest.mark.parametrize("run_seed", RUN_SEEDS)
def test_first_10000_episode_seeds_unchanged(run_seed):
    got = [training_episode_seed(run_seed, i) for i in range(EPISODES_PER_RUN_SEED)]
    assert got == [100_000 + run_seed * 10_000 + i for i in range(EPISODES_PER_RUN_SEED)]  # base formula


def test_extended_episode_seeds():
    assert training_episode_seed(0, 10_000) == 1_010_000
    assert training_episode_seed(4, 59_999) == 5_059_999
    assert training_episode_seed(2, 12_345) == 3_012_345
    assert MAX_EPISODES_PER_RUN == 60_000
    for bad in (-1, 60_000):
        with pytest.raises(ValueError):
            training_episode_seed(0, bad)


def test_no_seed_range_overlaps():
    ranges = {"validation": set(VALIDATION_SEEDS), "test": set(TEST_SEEDS), "pilot": set(range(30000, 30020)),
              "probe": set(range(40000, 41200)), "diagnosis": set(range(50000, 50020))}
    for r in RUN_SEEDS:
        ranges[f"train{r}"] = {training_episode_seed(r, i) for i in range(MAX_EPISODES_PER_RUN)}
    names = list(ranges)
    assert sum(len(ranges[n]) for n in names) == len(set().union(*ranges.values()))
    assert all(len(ranges[f"train{r}"]) == MAX_EPISODES_PER_RUN for r in RUN_SEEDS)


def test_budget_cap():
    IPPOConfig(total_steps=30_000_000)
    with pytest.raises(ValueError):
        IPPOConfig(total_steps=30_005_000)


def test_collect_uses_extended_seeds_after_10000_episodes():
    tr = IPPOTrainer(IPPOConfig(run_seed=0, total_steps=30_000_000, eval_interval=0))
    seen = []
    reset = tr.env.reset
    tr.env.reset = lambda seed: (seen.append(seed), reset(seed))[1]
    tr.episodes = EPISODES_PER_RUN_SEED - 1
    tr.collect()
    assert seen == [109_999] + list(range(1_010_000, 1_010_009))


# ------------------------------------------------------------------ long-training schedule and checkpoints
def test_defaults_unchanged():
    c = IPPOConfig()
    assert (c.late_eval_interval, c.late_eval_from, c.checkpoint_steps, c.critic) == (0, 2_000_000, None, "local")
    old = lambda s: s % c.eval_interval == 0  # noqa: E731  the default schedule
    assert all(c.eval_due(s) == old(s) for s in range(0, 30_000_001, 5000))
    assert not IPPOConfig(eval_interval=0).eval_due(100_000)


def test_late_schedule():
    c = IPPOConfig(total_steps=20_000_000, late_eval_interval=500_000)
    due = [s for s in range(0, 20_000_001, 5000) if c.eval_due(s)]
    assert due[:21] == list(range(0, 2_000_001, 100_000))  # as the main runs up to and including 2*10^6
    assert due[21:] == list(range(2_500_000, 20_000_001, 500_000))
    assert len(due) == 57 and len([s for s in range(0, 30_000_001, 5000)
                                   if replace(c, total_steps=30_000_000).eval_due(s)]) == 77  # number of validation points
    with pytest.raises(ValueError):
        IPPOConfig(late_eval_interval=7000)
    with pytest.raises(ValueError):
        IPPOConfig(checkpoint_steps=(12_345,))


def _ckpts(out):
    d = os.path.join(out, "checkpoints")
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


def test_default_checkpoints_at_every_validation_point(tmp_path):
    out = str(tmp_path / "run")
    IPPOTrainer(IPPOConfig(total_steps=10_000, eval_interval=5000, **TINY), out_dir=out).train(verbose=False)
    assert _ckpts(out) == ["step_00000000.pt", "step_00005000.pt", "step_00010000.pt"]
    assert os.path.exists(os.path.join(out, "final.pt"))


def test_late_schedule_and_checkpoint_list_in_training(tmp_path):
    out = str(tmp_path / "run")
    cfg = IPPOConfig(total_steps=20_000, eval_interval=5000, late_eval_from=10_000, late_eval_interval=10_000,
                     checkpoint_steps=(15_000, 20_000), **TINY)
    tr = IPPOTrainer(cfg, out_dir=out)
    tr.train(verbose=False)
    assert [r["steps"] for r in tr.eval_log] == [0, 5000, 10_000, 20_000]
    assert _ckpts(out) == ["step_00015000.pt", "step_00020000.pt"]
    policy, cfg2 = load_policy(os.path.join(out, "checkpoints", "step_00020000.pt"))
    assert cfg2 == cfg and cfg2.checkpoint_steps == (15_000, 20_000)
    s1, s2 = tr.policy.state_dict(), policy.state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)  # the last checkpoint is the final model


def test_schedule_and_checkpoints_do_not_change_training():
    keys = ("train/deliveries_mean", "carrier/loss", "picker/loss", "carrier/approx_kl")
    base = IPPOConfig(messages=True, total_steps=15_000, eval_interval=5000, **TINY)
    other = replace(base, late_eval_from=5000, late_eval_interval=10_000, checkpoint_steps=(10_000,))
    logs = []
    for cfg in (base, other):
        tr = IPPOTrainer(cfg)
        tr.train(verbose=False)
        logs.append([[r[k] for k in keys] for r in tr.train_log])
    assert logs[0] == logs[1]


# ------------------------------------------------------------------ E1 critic
@pytest.mark.parametrize("messages", [False, True])
def test_obs_without_messages(messages):
    env = MessageEnv(messages=messages)
    msg = env.layout["messages"]
    missing = np.tile(np.eye(1, 11)[0], 2)  # missing = 1, zero payload, for both slots
    obs, need = env.reset(100_000)
    rng = np.random.default_rng(0)
    differs = 0
    for _ in range(200):
        for i in range(env.n_agents):
            o, c = env.obs(i), env.obs_without_messages(i)
            keep = np.ones(env.obs_size, bool)
            keep[msg] = False
            assert np.array_equal(o[keep], c[keep])
            assert np.array_equal(c[msg], missing)
            if messages:
                differs += not np.array_equal(o, c)
            else:
                assert np.array_equal(o, c)  # condition A: identical to the observation
        dec = {i: int(rng.choice(np.flatnonzero(env.mask(i)))) for i in need}
        obs, _, truncated, _, need = env.step(dec)
    assert (differs > 0) == messages


def test_e1_config():
    e = IPPOConfig(critic="local_nomsg", messages=True)
    assert e.algo == "IPPO"
    da, db = asdict(replace(e, messages=False)), asdict(e)
    assert {k for k in da if da[k] != db[k]} == {"messages"}
    assert make_critic_input(IPPOConfig(), make_env(IPPOConfig())) is None


def test_e1_actor_side_identical_and_critic_sees_no_messages():
    ippo = IPPOConfig(messages=True)
    e1 = replace(ippo, critic="local_nomsg")
    env_i = make_env(ippo)
    policy = build_policy(ippo, env_i)
    buf_i = collect_episode(env_i, policy, 100_000, ippo.gamma, torch.Generator().manual_seed(0), None)
    env_e = make_env(e1)
    buf_e = collect_episode(env_e, policy, 100_000, e1.gamma, torch.Generator().manual_seed(0),
                            make_critic_input(e1, env_e))
    msg = env_e.layout["messages"]
    some_msg = False
    for ti, te in zip(buf_i.traj, buf_e.traj):
        assert [(x.t, x.action, x.logp) for x in ti] == [(x.t, x.action, x.logp) for x in te]
        for x in te:
            assert np.array_equal(np.delete(x.obs, np.r_[msg]), np.delete(x.critic_obs, np.r_[msg]))
            assert x.critic_obs[msg][0] == 1 and x.critic_obs[msg][11] == 1 and x.critic_obs[msg].sum() == 2
            assert x.value == pytest.approx(policy.value(_agent(env_e, x.obs), x.critic_obs), abs=1e-6)
            some_msg |= not np.array_equal(x.obs, x.critic_obs)
    assert some_msg


def _agent(env, o):
    return int(np.argmax(o[env.layout["id"]]))


def test_e1_without_messages_is_ippo_a():
    """with messages=False the E1 critic input equals the obs, so training is IPPO-A exactly."""
    logs = []
    for critic in ("local", "local_nomsg"):
        tr = IPPOTrainer(IPPOConfig(messages=False, critic=critic, total_steps=10_000, eval_interval=0))
        tr.train(verbose=False)
        logs.append([{k: v for k, v in r.items() if not k.startswith("time/")} for r in tr.train_log])
        logs[-1].append({k: v.clone() for k, v in tr.policy.state_dict().items()})
    for r1, r2 in zip(logs[0][:-1], logs[1][:-1]):
        assert r1 == r2
    assert all(torch.equal(logs[0][-1][k], logs[1][-1][k]) for k in logs[0][-1])


# ------------------------------------------------------------------ CLI
def _load_script():
    spec = importlib.util.spec_from_file_location("train_ippo", os.path.join(ROOT, "scripts", "train_ippo.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("condition", ["A", "B"])
def test_cli(condition):
    tr = _load_script()
    base = ["--condition", condition, "--run-seed", "1", "--steps", "20000000"]
    cfg = tr.build_config(tr.parse_args(base))
    assert cfg == IPPOConfig(messages=condition == "B", run_seed=1, total_steps=20_000_000)  # defaults unchanged
    args = tr.parse_args([*base, "--late-eval-interval", "500000", "--checkpoint-steps", "2000000", "5000000",
                          "10000000", "20000000", "--critic", "state"])
    cfg = tr.build_config(args)
    assert cfg == IPPOConfig(messages=condition == "B", run_seed=1, total_steps=20_000_000, critic="state",
                             late_eval_interval=500_000, late_eval_from=2_000_000,
                             checkpoint_steps=(2_000_000, 5_000_000, 10_000_000, 20_000_000))
    args = tr.parse_args(["--condition", condition, "--run-seed", "1", "--steps", "2000000", "--critic", "local_nomsg"])
    assert tr.build_config(args).critic == "local_nomsg"
    assert tr.default_out(args) == os.path.join("results", "e1", f"{condition}_seed1_2000000")
