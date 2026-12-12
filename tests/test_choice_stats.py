"""Tests for the carrier choice statistics (src/agents/choice_stats.py) and critic explained variance
(src/agents/critic_ev.py) (Report §4.4.4, §4.5)."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from src.agents.choice_stats import (KINDS, TIMING, choice_summary, classify_decision, evaluate_with_choices,
                                     records_match, run_with_choices, scripted_with_choices)
from src.agents.critic_ev import collect_eval_episodes, critic_ev, explained_variance, mc_returns
from src.agents.ippo import IPPOConfig, build_policy, evaluate, make_env
from src.agents.macro import Transition, episode_advantages
from src.agents.scripted import ScriptedPolicy

SEEDS = (20000, 20001)


def _strip(recs):
    return [{k: v for k, v in r.items() if k not in TIMING} for r in recs]


# ------------------------------------------------------------------ choice statistics
@pytest.mark.parametrize("messages", [False, True], ids=["A", "B"])
def test_evaluate_with_choices_equals_evaluate(messages):
    """The classification draws no random numbers: the episodes are exactly `ippo.evaluate`'s."""
    cfg = IPPOConfig(messages=messages)
    env = make_env(cfg)
    policy = build_policy(cfg, env)
    want = evaluate(env, policy, SEEDS, greedy=False)
    got, choices = evaluate_with_choices(env, policy, SEEDS, greedy=False)
    assert _strip(got) == _strip(want)
    assert records_match(want, got) == []
    assert choices and {c["seed"] for c in choices} == set(SEEDS)


def test_choice_records_follow_the_counting_rule():
    """Only carriers, never W-step checks, only >= 2 non-wait options; chance = |nearest| / |options|."""
    cfg = IPPOConfig()
    env = make_env(cfg)
    policy = build_policy(cfg, env)
    gen = torch.Generator().manual_seed(0)
    seen = {"picker": 0, "w_check": 0, "few_options": 0, "counted": 0}
    wait = env.amap.wait("carrier")

    def act(i, o, m):
        a = policy.act(i, o, m, gen)[0]
        rec = classify_decision(env, i, m, a)
        non_wait = int(m.sum()) - int(m[wait]) if i < env.n_carriers else None
        if i >= env.n_carriers:
            seen["picker"] += 1
            assert rec is None
        elif env.dec.ctl[i].w_check:
            seen["w_check"] += 1
            assert rec is None
        elif non_wait < 2:
            seen["few_options"] += 1
            assert rec is None
        else:
            seen["counted"] += 1
            assert rec["kind"] in KINDS and rec["n_options"] == non_wait
            assert 1 <= rec["n_nearest"] <= rec["n_options"]
            assert rec["chance"] == pytest.approx(rec["n_nearest"] / rec["n_options"])
            assert not (rec["wait"] and rec["hit"])
        return a

    _, choices = run_with_choices(env, act, 20000)
    assert all(v > 0 for v in seen.values()), seen
    assert len(choices) == seen["counted"]


def test_scripted_a_always_chooses_the_nearest():
    """Reference: scripted-A follows both distance rules (hit 1.00)."""
    env = make_env(IPPOConfig(messages=False))
    _, choices = scripted_with_choices(env, ScriptedPolicy.from_env(env, use_messages=False).act, SEEDS)
    s = choice_summary(choices)
    for kind in ("request", "deliver"):
        assert s[kind]["n"] > 0 and s[kind]["hit"] == 1.0 and s[kind]["wait"] == 0.0
        assert 0 < s[kind]["chance"] < 1


def test_choice_summary_pools_decisions():
    recs = [dict(kind="deliver", hit=True, chance=1 / 6, wait=False),
            dict(kind="deliver", hit=False, chance=2 / 6, wait=False),
            dict(kind="deliver", hit=False, chance=1 / 6, wait=True),
            dict(kind="request", hit=True, chance=0.5, wait=False)]
    s = choice_summary(recs)
    assert s["deliver"] == dict(n=3, hit=pytest.approx(1 / 3), chance=pytest.approx(4 / 18), wait=pytest.approx(1 / 3))
    assert s["request"]["n"] == 1 and s["request"]["hit"] == 1.0
    assert s["return"] == dict(n=0, hit=None, chance=None, wait=None)


def test_records_match():
    stored = [dict(seed=1, deliveries=3, wall_time=0.1), dict(seed=2, deliveries=4, wall_time=0.2)]
    fresh = [dict(seed=1, deliveries=3, wall_time=9.0, new_key=1), dict(seed=2, deliveries=4, wall_time=9.0)]
    assert records_match(stored, fresh) == []  # timing skipped, keys only in fresh ignored
    fresh[1]["deliveries"] = 5
    assert records_match(stored, fresh) == [(1, "deliveries")]
    assert records_match(stored, fresh[:1])[0][0] == "length"


# ------------------------------------------------------------------ explained variance
def _tr(reward, tau, value, next_value=None, truncated=False, t=0):
    return Transition(obs=np.zeros(1), mask=np.ones(1, bool), action=0, logp=0.0, value=value, t=t, reward=reward,
                      tau=tau, next_value=next_value, truncated=truncated)


def test_mc_returns_by_hand():
    g = 0.9
    traj = [_tr(1.0, 2, 5.0, 7.0), _tr(0.0, 1, 7.0, 3.0), _tr(2.0, 3, 3.0, 10.0, truncated=True)]
    g3 = 2.0 + g ** 3 * 10.0  # bootstrapped with V(T) only
    g2 = 0.0 + g * g3
    g1 = 1.0 + g ** 2 * g2  # the critic's values 7.0 and 3.0 are not used
    assert mc_returns(traj, g) == pytest.approx([g1, g2, g3])
    with pytest.raises(ValueError):
        mc_returns(traj[:2], g)  # not closed at T


@pytest.mark.parametrize("critic", ["local", "state"])
def test_mc_returns_equal_gae_with_lambda_1(critic):
    cfg = IPPOConfig(critic=critic)
    policy = build_policy(cfg, make_env(cfg))
    (buf,) = collect_eval_episodes(cfg, policy, (10000,))
    for i, (adv, ret) in enumerate(episode_advantages(buf, cfg.gamma, lam=1.0)):
        assert mc_returns(buf.traj[i], cfg.gamma) == pytest.approx(ret, rel=1e-9, abs=1e-9)
    lam95 = episode_advantages(buf, cfg.gamma, lam=0.95)
    assert not np.allclose(lam95[0][1], mc_returns(buf.traj[0], cfg.gamma))  # the training target differs


def test_explained_variance():
    g = np.array([1.0, 2.0, 3.0, 6.0])
    assert explained_variance(g, g) == pytest.approx(1.0)
    assert explained_variance(g, np.full(4, g.mean())) == pytest.approx(0.0)
    assert explained_variance(g, g + 5.0) == pytest.approx(1.0)  # a constant offset is not penalized
    assert explained_variance(g, g[::-1]) < 0
    assert np.isnan(explained_variance(np.ones(3), np.zeros(3)))


@pytest.mark.parametrize("messages", [False, True], ids=["A", "B"])
def test_critic_ev_uses_each_learners_own_critic(messages):
    """IPPO: V(o); MAPPO: V(s) (the value used in training). Episodes are the evaluation episodes."""
    ippo = IPPOConfig(messages=messages)
    mappo = replace(ippo, critic="state")
    env = make_env(ippo)
    policy = build_policy(ippo, env)
    seeds = (10000, 10001)
    deliv = [r["deliveries"] for r in evaluate(env, policy, seeds, greedy=False)]
    bi = collect_eval_episodes(ippo, policy, seeds)
    bm = collect_eval_episodes(mappo, policy, seeds)
    for b_i, b_m in zip(bi, bm):
        for i, (ti, tm) in enumerate(zip(b_i.traj, b_m.traj)):
            assert [x.action for x in ti] == [x.action for x in tm]
            for x in ti:
                assert x.critic_obs is None and x.value == pytest.approx(policy.value(i, x.obs), abs=1e-6)
            for x in tm:
                assert x.value == pytest.approx(policy.value(i, x.critic_obs), abs=1e-6)
    r_i, r_m = critic_ev(ippo, policy, seeds), critic_ev(mappo, policy, seeds)
    assert r_i["deliveries"] == r_m["deliveries"] == deliv
    for role in ("carrier", "picker"):
        assert r_i[role]["n"] == r_m[role]["n"] > 0
        assert r_i[role]["mean_V"] != pytest.approx(r_m[role]["mean_V"], abs=1e-9)
        assert np.isfinite(r_i[role]["ev"]) and np.isfinite(r_m[role]["ev"])
