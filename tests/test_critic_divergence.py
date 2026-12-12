"""Tests for the critic-divergence helpers (Report §4.6.2-4.6.3): definitions on synthetic series, and the stored
outputs against the raw logs (skipped when results/, which is not in the repository, is missing)."""

import csv
import os

import numpy as np
import pytest

from src.viz import divergence as D
from src.viz import report_data as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGDATA = os.path.join(ROOT, "report", "figures", "data")
HAVE_RESULTS = os.path.isdir(os.path.join(RESULTS, "e2"))


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------- definitions
def test_first_above_and_sustained():
    steps = np.arange(0, 100, 10)
    sm = np.array([0, 2, 0, 2, 2, 2, 0, 2, 2, 2.0])
    assert D.first_above(steps, sm, 1.0) == 10
    assert D.first_sustained(steps, sm > 1.0, 20) == 30  # 30..50 spans 20 steps; 10 alone spans 0
    assert D.first_sustained(steps, sm > 1.0, 30) is None  # no run spans 30 steps
    assert R.onset(steps, sm, 1.0) == 70  # stays above to the end
    assert D.first_above(steps, sm, 5.0) is None


def test_onsets_fields_and_run_onset():
    steps = np.arange(5000, 5000 * 601, 5000)
    v = np.full(600, 0.12)
    v[300:] = 10.0  # jump at update 300 (step 1.505M), above 1.0 for 1.5M steps to the end
    o = D.onsets(steps, v)
    assert o["onset"] == o["first_above"] == o["sustained_1M"] == int(steps[300])
    assert o["onset_sens"] == int(steps[300]) and o["max_rolling"] == 10.0
    assert D.run_onset({"carrier": None, "picker": None}) is None
    assert D.run_onset({"carrier": 30, "picker": 20}) == 20


def test_departure_direction_and_span():
    steps = np.arange(0, 10_000_001, 500_000)
    sm = np.ones(len(steps))
    sm[(steps >= 2_000_000) & (steps <= 5_000_000)] = [1.0, 1.1, 0.9, 1.0, 1.05, 0.95, 1.0]
    sm[steps > 5_000_000] = 1.0  # inside the band: no departure
    assert D.departure(steps, sm) == (None, 0)
    sm2 = sm.copy()
    sm2[steps >= 7_000_000] = 0.5  # below the band from 7M to the end
    assert D.departure(steps, sm2) == (7_000_000, -1)
    sm3 = sm.copy()
    sm3[steps == 6_000_000] = 2.0  # a single point above: spans 0 < 0.5M
    assert D.departure(steps, sm3) == (None, 0)
    with pytest.raises(ValueError):
        D.departure(steps[steps > 6_000_000], sm[steps > 6_000_000])


def test_window_value_and_relation():
    steps = np.array([1, 2, 3, 4, 5])
    sm = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert D.window_value(steps, sm, 1, 3) == 2.5  # steps 2, 3
    assert np.isnan(D.window_value(steps, sm, 10, 20))
    assert D.relation(None, 1_000_000) == "none"
    assert D.relation(500_000, None) == "no-onset"
    assert D.relation(700_000, 1_000_000) == "before"
    assert D.relation(800_000, 1_000_000) == "same"
    assert D.relation(1_250_000, 1_000_000) == "after"


def test_h3_reading_rule():
    ent, pw = ("entropy", "carrier", -1), ("wait_frac", "picker", -1)
    b_none = [{} for _ in range(5)]
    a_before = [{ent: "before"} for _ in range(4)] + [{ent: "after"}]
    assert D.h3_reading(a_before, b_none) == "supported"
    b_shared = [{ent: True} for _ in range(4)] + [{}]
    assert D.h3_reading(a_before, b_shared) == "not supported"  # B, which did not diverge, has the same departure
    a_mixed = [{pw: "before"} for _ in range(3)] + [{pw: "after"}, {}]
    assert D.h3_reading(a_mixed, b_none) == "cannot judge"
    assert D.h3_reading([{pw: "after"}] * 4 + [{pw: "before"}], b_none) == "not supported"
    a_up = [{("entropy", "carrier", +1): "before"} for _ in range(5)]  # entropy rising is not an H3 departure
    assert D.h3_reading(a_up, b_none) == "not supported"


# ----------------------------------------------------------------------------- stored outputs vs raw logs
@pytest.mark.skipif(not HAVE_RESULTS, reason="results/ not present")
def test_s7_value_loss_matches_fig3_and_train_logs():
    s7 = rows(os.path.join(FIGDATA, "S7_value_loss.csv"))
    fig3 = {(r["series"], int(r["run_seed"]), int(r["steps"])): float(r["value_loss_rolling_median_21"])
            for r in rows(os.path.join(FIGDATA, "fig3_carrier_value_loss.csv"))}
    n = 0
    for r in s7:
        if r["role"] == "carrier":
            key = (r["series"], int(r["run_seed"]), int(r["steps"]))
            assert float(r["value_loss_rolling_median_21"]) == pytest.approx(fig3[key], rel=1e-4)
            n += 1
    assert n == 2 * 5 * 1000
    raw = R.value_loss(RESULTS, column="picker/value_loss")
    for seed, (steps, vals) in raw["IPPO-A"].items():
        sm = R.rolling_median(vals, 21)[::4]
        got = [float(r["value_loss_rolling_median_21"]) for r in s7
               if r["series"] == "IPPO-A" and int(r["run_seed"]) == seed and r["role"] == "picker"]
        np.testing.assert_allclose(got, sm, rtol=1e-4)


@pytest.mark.skipif(not HAVE_RESULTS, reason="results/ not present")
def test_onsets_csv_matches_raw_logs_and_recorded_onsets():
    on = rows(os.path.join(FIGDATA, "S7_onsets.csv"))
    got = {(r["series"], int(r["run_seed"]), r["role"]): int(r["onset"]) for r in on}
    # every diverged critic (rolling median above 1.0 to the end): IPPO-A x 5 seeds x 2 roles + MAPPO-A seed 0 picker
    assert set(got) == {("IPPO-A", s, role) for s in range(5) for role in D.ROLES} | {("MAPPO-A", 0, "picker")}
    for (series, seed, role), onset in got.items():
        lrn, c = series.split("-")
        t = D.read_csv_columns(os.path.join(D.run_dir(RESULTS, lrn, c, seed), "train.csv"))
        assert D.onsets(t["steps"], t[f"{role}/value_loss"])["onset"] == onset
    assert got[("MAPPO-A", 0, "picker")] == 10_795_000
    assert min(v for (s, _, _), v in got.items() if s == "IPPO-A") == 8_545_000
    assert max(v for (s, _, _), v in got.items() if s == "IPPO-A") == 15_270_000


# ----------------------------------------------------------------------------- parts (b), (c), (e)
def test_bounds_helpers():
    x = np.array([-1.0, 0.0, 5.0, 200.0, 250.0])
    assert D.outside(x).tolist() == [True, False, False, False, True]
    assert D.dist_outside(x).tolist() == [1.0, 0.0, 0.0, 0.0, 50.0]
    assert D.side(x).tolist() == [-1, 0, 0, 0, 1]
    assert D.same_side_fraction(np.array([-1.0, 300.0, 1.0]), np.array([-2.0, 1.0, 500.0])) == 0.5
    assert np.isnan(D.same_side_fraction(np.array([1.0]), np.array([1.0])))
    assert D.outside(np.array([3.0, 4.0]), 0.0, 3.6).tolist() == [False, True]


def test_mc_returns_match_critic_ev_and_bounds():
    from src.agents.critic_ev import mc_returns
    from src.agents.macro import Transition
    rewards, taus, vT = [0.0, 1.0, 0.99], [3, 2, 5], 2.5
    trs = [Transition(obs=np.zeros(1), mask=np.ones(1, bool), action=0, logp=0.0, value=0.0, t=t, reward=r, tau=tau)
           for t, r, tau in zip((0, 3, 5), rewards, taus)]
    trs[-1].truncated, trs[-1].next_value = True, vT
    np.testing.assert_allclose(D.mc_returns(rewards, taus, 0.99, vT), mc_returns(trs, 0.99))
    g_lo = D.mc_returns(rewards, taus, 0.99, 0.0)
    g = D.mc_returns(rewards, taus, 0.99, vT)
    t_frac = np.array([0, 3, 5]) / 10  # horizon 10
    g_hi = g_lo + 0.99 ** (10 * (1 - t_frac)) * 3.6
    assert np.all(g_lo <= g) and np.all(g <= g_hi)  # 0 <= V(o_T) <= U


def test_ev_ratio_and_time_bins():
    g = np.array([1.0, 2.0, 3.0, 4.0])
    assert D.explained_variance(g, g) == 1.0
    assert np.isnan(D.explained_variance(np.ones(3), np.zeros(3)))
    err2 = np.array([4.0, 0.0, 0.0, 0.0])
    assert D.error_ratio(err2, np.array([True, False, False, False])) == 4.0
    assert np.isnan(D.error_ratio(np.zeros(4), np.ones(4, bool)))
    t = np.array([0.1, 0.6, 0.95, 0.99])
    bins = D.time_bin_stats(t, np.array([1.0, 1.0, 10.0, 10.0]))
    assert [b["n"] for b in bins] == [1, 1, 2]
    assert bins[2]["err_share"] == pytest.approx(20 / 22) and bins[2]["n_share"] == 0.5
    assert not D.concentrated_late(bins)  # share 0.91 < 2 x 0.5
    bins = D.time_bin_stats(np.array([0.1, 0.2, 0.6, 0.95]), np.array([1.0, 1.0, 1.0, 30.0]))
    assert D.concentrated_late(bins)


def test_checkpoint_split_and_reading():
    assert D.checkpoint_split(8_545_000) == (5_000_000, 10_000_000)
    assert D.checkpoint_split(12_000_000) == (10_000_000, 20_000_000)
    assert D.reading(["support"] * 4 + ["neither"]) == "supported"
    assert D.reading(["against"] * 4 + ["support"]) == "not supported"
    assert D.reading(["support"] * 3 + ["against"] * 2) == "cannot judge"


def _stats(v, gae, g_lo, v_T=None, t_frac=None):
    n = len(v)
    return dict(v=np.array(v, float), gae=np.array(gae, float), g_lo=np.array(g_lo, float),
                v_T=np.array(v_T if v_T is not None else [1.0], float),
                t_frac=np.array(t_frac if t_frac is not None else np.linspace(0, 0.99, n), float))


def test_h1_run_rule():
    ok = _stats([1.0] * 20, [1.0] * 20, [1.5] * 20)
    drift = _stats([1.0] * 9 + [500.0] * 11, [1.0] * 9 + [480.0] * 11, [1.4] * 20)
    st = {2_000_000: ok, 5_000_000: ok, 10_000_000: ok, 20_000_000: drift}
    assert D.h1_run(st, 12_000_000, 3.6) == "support"
    minority = _stats([1.0] * 10 + [500.0] * 10, [1.0] * 10 + [480.0] * 10, [1.4] * 20)  # exactly half: no majority
    assert D.h1_run({**st, 20_000_000: minority}, 12_000_000, 3.6) == "neither"
    target_inside = _stats([1.0] * 18 + [500.0, 600.0], [1.0] * 20, [1.4] * 20)
    assert D.h1_run({**st, 20_000_000: target_inside}, 12_000_000, 3.6) == "against"
    assert D.h1_run({**st, 20_000_000: ok}, 12_000_000, 3.6) == "against"  # V inside [0, 200] and [0, U]
    returns_moved = _stats([1.0] * 18 + [500.0, 600.0], [1.0] * 18 + [480.0, 650.0], [10.0] * 20)
    assert D.h1_run({**st, 20_000_000: returns_moved}, 12_000_000, 3.6) == "neither"


def test_h2_and_h4_rules():
    assert D.h2_run(0.3, 0.6, 1.2, 1.0) == "support"
    assert D.h2_run(0.6, 0.3, 1.2, 1.0) == "against"
    assert D.h2_run(0.3, 0.6, 0.9, 1.0) == "against"
    assert D.h2_run(0.3, 0.6, 0.9, 0.8) == "neither"  # A's ratio larger but not > 1
    a = {("critic.4", 5_000_000): [1.0] * 5}
    b = {("critic.4", 5_000_000): [1.0] * 5}
    assert D.h4_reading(a, b, True) == "not supported"
    assert D.h4_reading(a, b, False) == "supported"  # an input outside [0, 1]
    assert D.h4_reading({("critic.4", 5_000_000): [4.0] * 4}, b, True) == "supported"
    assert D.h4_reading({("critic.4", 5_000_000): [4.0] * 4}, {("critic.4", 5_000_000): [4.0] * 5}, True) \
        == "cannot judge"
    assert D.h4_reading({("critic.4", 10_000_000): [4.0] * 3}, {("critic.4", 10_000_000): [1.0] * 5}, True) \
        == "cannot judge"  # fewer than 4 eligible runs


def test_h5_run_rule():
    ok = _stats([1.0] * 20, [1.0] * 20, [1.5] * 20, v_T=[1.0] * 3)
    late = np.r_[np.linspace(0, 0.85, 18), [0.95, 0.99]]
    drift = _stats([1.0] * 18 + [300.0, 400.0], [1.0] * 18 + [5.0, 5.0], [1.0] * 20, v_T=[900.0] * 3, t_frac=late)
    st = {2_000_000: ok, 5_000_000: ok, 10_000_000: ok, 20_000_000: drift}
    assert D.h5_run(st, 12_000_000) == "support"
    early_t = _stats([1.0] * 20, [1.0] * 20, [1.0] * 20, v_T=[300.0] * 3, t_frac=late)
    assert D.h5_run({**st, 10_000_000: early_t}, 12_000_000) == "support"
    vt_inside = _stats([1.0] * 18 + [300.0, 400.0], [1.0] * 20, [1.0] * 20, v_T=[2.0] * 3, t_frac=late)
    assert D.h5_run({**st, 20_000_000: vt_inside}, 12_000_000) == "against"
    early_err = np.r_[[0.1, 0.2], np.linspace(0.3, 0.99, 18)]
    spread = _stats([300.0, 400.0] + [1.0] * 18, [1.0] * 20, [1.0] * 20, v_T=[900.0] * 3, t_frac=early_err)
    assert D.h5_run({**st, 20_000_000: spread}, 12_000_000) == "neither"  # error not in the last bin


def _values_script():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "critic_divergence_values", os.path.join(ROOT, "scripts", "checks", "critic_divergence_values.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CKPT = os.path.join(RESULTS, "e2", "ippo", "A_seed0_20000000", "checkpoints", "step_02000000.pt")


@pytest.mark.skipif(not os.path.exists(CKPT), reason="results/ not present")
@pytest.mark.parametrize("learner,cond", [("IPPO", "A"), ("MAPPO", "B")])
def test_instrumented_copy_equals_evaluation_episode(learner, cond):
    from src.agents.critic_ev import collect_eval_episodes
    from src.agents.ippo import load_policy, make_critic_input, make_env
    mod = _values_script()
    policy, cfg = load_policy(os.path.join(D.run_dir(RESULTS, learner, cond, 0), "checkpoints", "step_02000000.pt"))
    ref = collect_eval_episodes(cfg, policy, [10003])[0]
    env = make_env(cfg)
    mine, meta = mod.collect(env, policy, 10003, cfg.gamma, make_critic_input(cfg, env))
    for i, (ta, tb) in enumerate(zip(ref.traj, mine.traj)):
        assert len(ta) == len(tb) == len(meta[i])
        for a, b in zip(ta, tb):
            assert (a.t, a.action, a.tau, a.value, a.next_value, a.reward, a.logp) == \
                   (b.t, b.action, b.tau, b.value, b.next_value, b.reward, b.logp)
    kinds = {k for m in meta[:2] for k, _ in m}
    assert kinds <= set(D.CARRIER_TYPES)  # no 'w_check_requested' carrier decisions
    assert {k for k, _ in meta[2]} <= set(D.PICKER_TYPES)


@pytest.mark.skipif(not os.path.exists(CKPT), reason="results/ not present")
def test_gae_target_and_grad_stats():
    from src.agents.ippo import load_policy, make_critic_input, make_env
    from src.agents.macro import episode_advantages
    mod = _values_script()
    policy, cfg = load_policy(CKPT)
    env = make_env(cfg)
    buf, _ = mod.collect(env, policy, 10000, cfg.gamma, make_critic_input(cfg, env))
    adv, ret = episode_advantages(buf, cfg.gamma, 0.95)[0]
    traj = buf.traj[0]
    np.testing.assert_allclose(ret, adv + np.array([tr.value for tr in traj]))
    lam1 = episode_advantages(buf, cfg.gamma, 1.0)[0][1]  # GAE with lambda = 1 is the MC return
    np.testing.assert_allclose(lam1, D.mc_returns([tr.reward for tr in traj], [tr.tau for tr in traj], cfg.gamma,
                                                  traj[-1].next_value), rtol=1e-9, atol=1e-9)
    from dataclasses import replace

    import torch
    rows = [(tr.obs, tr.mask, tr.action, tr.logp, a, r) for tr, a, r in zip(traj, adv, ret)]
    t = lambda k, dt: torch.as_tensor(np.array([x[k] for x in rows]), dtype=dt)  # noqa: E731
    before = [p.detach().clone() for p in policy.nets["carrier"].parameters()]
    g = mod.grad_stats(policy.nets["carrier"], (t(0, torch.float32), t(1, torch.bool), t(2, torch.long),
                                                t(3, torch.float32), t(4, torch.float32), t(5, torch.float32),
                                                t(0, torch.float32)), replace(cfg, minibatches=1))
    assert g["ratio_max_dev"] < 1e-5  # same parameters as the rollout: ratio = 1
    assert g["g_total"] == pytest.approx((g["g_actor"] ** 2 + g["g_critic"] ** 2) ** 0.5, rel=1e-6)
    assert g["g_actor_clipped"] <= g["g_actor"] + 1e-12 and 0 < g["clip_coef"] <= 1
    assert all(torch.equal(a, b) for a, b in zip(before, policy.nets["carrier"].parameters()))  # no step taken
