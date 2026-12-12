"""Tests for MAPPO = the IPPO trainer with a centralized global-state critic (critic="state"), everything else
equal (Report §3.4, §4.5)."""

import importlib.util
import json
import os
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from src.agents.ippo import (IPPOConfig, IPPOTrainer, build_policy, collect_episode, load_policy, make_critic_input,
                             make_env)
from src.agents.ppo import ppo_update
from src.envs.state import build_state, state_layout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 100_000
T = 500


def _collect(cfg, policy=None, gen_seed=0):
    env = make_env(cfg)
    policy = policy or build_policy(cfg, env)
    buf = collect_episode(env, policy, SEED, cfg.gamma, torch.Generator().manual_seed(gen_seed),
                          make_critic_input(cfg, env))
    return env, policy, buf


@pytest.fixture(scope="module", params=[False, True], ids=["A", "B"])
def pair(request):
    """The same policy weights collect one episode as IPPO and as MAPPO (same seeds)."""
    ippo = IPPOConfig(messages=request.param)
    mappo = replace(ippo, critic="state")
    env_i, policy, buf_i = _collect(ippo)
    env_m, _, buf_m = _collect(mappo, policy=policy)
    return mappo, policy, env_m, buf_i, buf_m


# ------------------------------------------------------------------ config and init
def test_config_switch():
    with pytest.raises(ValueError):
        IPPOConfig(critic="global")
    a, m = IPPOConfig(), IPPOConfig(critic="state")
    assert IPPOConfig().critic == "local" and (a.algo, m.algo) == ("IPPO", "MAPPO")
    da, dm = asdict(a), asdict(m)
    assert {k for k in da if da[k] != dm[k]} == {"critic"}
    ma, mb = asdict(replace(m, messages=False)), asdict(replace(m, messages=True))
    assert {k for k in ma if ma[k] != mb[k]} == {"messages"}  # A and B identical


@pytest.mark.parametrize("messages", [False, True])
def test_mappo_starts_from_the_ippo_init(messages):
    """same network sizes and, for the same run seed, the same initial weights as IPPO."""
    i_cfg = IPPOConfig(messages=messages, run_seed=3)
    m_cfg = replace(i_cfg, critic="state")
    s1, s2 = IPPOTrainer(i_cfg).policy.state_dict(), IPPOTrainer(m_cfg).policy.state_dict()
    assert s1.keys() == s2.keys() and all(torch.equal(s1[k], s2[k]) for k in s1)
    env = make_env(m_cfg)
    assert state_layout(env).size == env.obs_size == 139


def test_ippo_has_no_critic_input():
    assert make_critic_input(IPPOConfig(), make_env(IPPOConfig())) is None
    cfg = IPPOConfig(total_steps=1000, episodes_per_update=2, eval_interval=0)
    tr = IPPOTrainer(cfg)
    bufs = tr.collect()
    assert all(x.critic_obs is None for b in bufs for traj in b.traj for x in traj)
    assert all(b.critic_obs is None for b in tr.role_batches(bufs).values())


# ------------------------------------------------------------------ rollout
def test_actor_side_identical_to_ippo(pair):
    """Same weights and generator: MAPPO takes exactly IPPO's actions; only the values differ."""
    _, _, _, buf_i, buf_m = pair
    differ = 0
    for ti, tm in zip(buf_i.traj, buf_m.traj):
        assert len(ti) == len(tm)
        for a, b in zip(ti, tm):
            assert (a.t, a.action, a.tau, a.reward) == (b.t, b.action, b.tau, b.reward)
            assert a.logp == b.logp and np.array_equal(a.obs, b.obs) and np.array_equal(a.mask, b.mask)
            differ += a.value != b.value
    assert differ > 0


def test_values_are_v_of_the_state_at_each_decision(pair):
    cfg, policy, env, _, buf = pair
    L = state_layout(env)
    for i, traj in enumerate(buf.traj):
        for tr in traj:
            s = tr.critic_obs
            assert s.shape == (139,) and np.flatnonzero(s[L["id"]]).tolist() == [i]
            assert s[L["time"]][0] == pytest.approx(tr.t / T)
            assert tr.value == pytest.approx(policy.value(i, s), abs=1e-6)
            # the agent's own block of the state equals the own blocks of the obs the actor saw
            for f in ("pos", "target", "carrying", "phase", "wait"):
                assert np.array_equal(s[L.agent_field(i, f)], tr.obs[env.layout[f]])


def test_truncation_bootstrap_uses_v_of_s_T(pair):
    """Bootstrap with the state: every open transition closes at T with V(s_T, i)."""
    _, policy, env, _, buf = pair
    assert env.core.t == T
    for i in range(env.n_agents):
        last = buf.traj[i][-1]
        assert last.truncated and last.t + last.tau == T
        assert last.next_value == pytest.approx(policy.value(i, build_state(env, i)), abs=1e-6)
        assert last.next_value != pytest.approx(policy.value(i, env.obs(i)), abs=1e-9)


# ------------------------------------------------------------------ update
def test_update_fits_the_critic_on_the_state():
    cfg = IPPOConfig(critic="state", total_steps=1000, episodes_per_update=2, eval_interval=0)
    tr = IPPOTrainer(cfg)
    batches = tr.role_batches(tr.collect())
    for role, b in batches.items():
        assert b.critic_obs is not None and b.critic_obs.shape == (len(b), 139)
        net = tr.policy.nets[role]
        with torch.no_grad():
            want = (b.ret - net.value(b.critic_obs)).pow(2).mean().item()
            local = (b.ret - net.value(b.obs)).pow(2).mean().item()
        assert want != pytest.approx(local)
        opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
        m = ppo_update(net, opt, b, epochs=1, minibatches=1, clip=cfg.clip, entropy_coef=cfg.entropy_coef,
                       value_coef=cfg.value_coef, max_grad_norm=cfg.max_grad_norm,
                       generator=torch.Generator().manual_seed(0))
        assert m["value_loss"] == pytest.approx(want, rel=1e-5)  # loss measured before the single step
        assert m["ratio_first"] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("messages", [False, True])
def test_short_mappo_training_is_reproducible(messages, tmp_path):
    cfg = IPPOConfig(critic="state", messages=messages, total_steps=10_000, eval_interval=5000,
                     eval_seeds=(10000,))
    t1, t2 = IPPOTrainer(cfg, out_dir=str(tmp_path / "run")), IPPOTrainer(cfg)
    t1.train(verbose=False)
    t2.train(verbose=False)
    keys = ("train/deliveries_mean", "carrier/loss", "picker/value_loss")
    assert [[r[k] for k in keys] for r in t1.train_log] == [[r[k] for k in keys] for r in t2.train_log]
    saved = json.loads((tmp_path / "run" / "config.json").read_text())
    assert (saved["critic"], saved["algo"]) == ("state", "MAPPO")
    policy, cfg2 = load_policy(str(tmp_path / "run" / "final.pt"))
    assert cfg2 == cfg
    s1, s2 = t1.policy.state_dict(), policy.state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)


# ------------------------------------------------------------------ CLI
def _load_script():
    spec = importlib.util.spec_from_file_location("train_ippo", os.path.join(ROOT, "scripts", "train_ippo.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("condition", ["A", "B"])
def test_cli_critic_flag(condition):
    tr = _load_script()
    base = ["--condition", condition, "--run-seed", "2", "--steps", "2000000"]
    args = tr.parse_args(base)
    assert tr.build_config(args).critic == "local"
    assert tr.default_out(args) == os.path.join("results", "ippo", f"{condition}_seed2_2000000")
    args = tr.parse_args([*base, "--critic", "state"])
    cfg = tr.build_config(args)
    assert cfg == IPPOConfig(messages=condition == "B", run_seed=2, total_steps=2_000_000, critic="state")
    assert tr.default_out(args) == os.path.join("results", "mappo", f"{condition}_seed2_2000000")
