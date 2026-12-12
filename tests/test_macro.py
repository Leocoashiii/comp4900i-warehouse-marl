"""Tests for macro-action transitions, gamma^tau discounting, truncation bootstrap and GAE (Report §3.4)."""

import numpy as np
import pytest

from src.agents.macro import EpisodeBuffer, episode_advantages, gae

G = 0.9


def hand_episode():
    """Agent 0 decides at 0, 3, 7; T = 10. Rewards r_1 = 1, r_3 = 2, r_6 = 1, r_9 = 1."""
    buf = EpisodeBuffer(n_agents=1, gamma=G)
    rewards = {1: 1.0, 3: 2.0, 6: 1.0, 9: 1.0}
    values = {0: 0.5, 3: 0.6, 7: 0.7}
    for t in range(10):
        if t in values:
            buf.decide(0, t, obs=np.zeros(3), mask=np.ones(2, bool), action=0, logp=0.0, value=values[t])
        buf.add_reward(t, rewards.get(t, 0.0))
    buf.truncate(10, {0: 0.8})
    return buf


def test_macro_rewards_and_taus_by_hand():
    traj = hand_episode().traj[0]
    assert [tr.t for tr in traj] == [0, 3, 7]
    assert [tr.tau for tr in traj] == [3, 4, 3]
    # R_0 = g^1 * 1; R_1 = 2 + g^3 * 1; R_2 = g^2 * 1  (r_{t_k} itself is included, undiscounted)
    assert traj[0].reward == pytest.approx(G)
    assert traj[1].reward == pytest.approx(2 + G ** 3)
    assert traj[2].reward == pytest.approx(G ** 2)
    assert [tr.reward_raw for tr in traj] == [1.0, 3.0, 1.0]
    assert [tr.next_value for tr in traj] == [0.6, 0.7, 0.8]
    assert [tr.truncated for tr in traj] == [False, False, True]


def test_truncation_bootstrap_is_gamma_tau_v_T():
    traj = hand_episode().traj[0]
    (adv, ret), = episode_advantages(hand_episode(), G, lam=0.0)
    last = traj[-1]
    # last target = R + g^(T - t_k) V(o_T) with T - t_k = 3
    assert ret[-1] == pytest.approx(G ** 2 + G ** 3 * 0.8)
    assert adv[-1] == pytest.approx(G ** 2 + G ** 3 * 0.8 - last.value)


def test_gae_lambda_zero_is_one_step_td():
    adv, ret = gae([1.0, 2.0], [0.5, 0.4], [0.4, 0.3], [2, 5], G, lam=0.0)
    assert adv[0] == pytest.approx(1.0 + G ** 2 * 0.4 - 0.5)
    assert adv[1] == pytest.approx(2.0 + G ** 5 * 0.3 - 0.4)
    assert ret == pytest.approx(adv + np.array([0.5, 0.4]))


def test_gae_lambda_one_is_discounted_monte_carlo():
    traj = hand_episode().traj[0]
    (adv, ret), = episode_advantages(hand_episode(), G, lam=1.0)
    # return from t_k = sum of g^(t - t_k) r_t up to T plus g^(T - t_k) V(o_T)
    r = {1: 1.0, 3: 2.0, 6: 1.0, 9: 1.0}
    for k, tr in enumerate(traj):
        mc = sum(G ** (t - tr.t) * v for t, v in r.items() if t >= tr.t) + G ** (10 - tr.t) * 0.8
        assert ret[k] == pytest.approx(mc)


def test_gae_general_lambda_by_hand():
    lam = 0.5
    R, V, NV, tau = [1.0, 0.0, 2.0], [0.3, 0.2, 0.1], [0.2, 0.1, 0.05], [1, 3, 2]
    d = [R[k] + G ** tau[k] * NV[k] - V[k] for k in range(3)]
    a2 = d[2]
    a1 = d[1] + G ** 3 * lam * a2
    a0 = d[0] + G ** 1 * lam * a1
    adv, _ = gae(R, V, NV, tau, G, lam)
    assert adv == pytest.approx([a0, a1, a2])


def test_zero_length_macro_action_rejected():
    buf = EpisodeBuffer(1, G)
    buf.decide(0, 0, np.zeros(1), np.ones(1, bool), 0, 0.0, 0.0)
    with pytest.raises(ValueError):
        buf.decide(0, 0, np.zeros(1), np.ones(1, bool), 0, 0.0, 0.0)


def test_open_transition_must_be_truncated_first():
    buf = EpisodeBuffer(1, G)
    buf.decide(0, 0, np.zeros(1), np.ones(1, bool), 0, 0.0, 0.0)
    buf.add_reward(0, 1.0)
    with pytest.raises(ValueError):
        episode_advantages(buf, G, 0.95)
