"""Tests for the test evaluation and comparisons (src/agents/test_eval.py, Report §4.3-4.4). Model tests use tiny
training runs and validation / pilot seeds, never the test seeds."""

import math
import os

import numpy as np
import pytest
import torch

from src.agents.heuristic import run_heuristic_episode
from src.agents.ippo import (TEST_SEEDS, VALIDATION_SEEDS, IPPOConfig, IPPOTrainer, evaluate, load_policy,
                             make_env, training_episode_seed)
from src.agents.runner import run_episode
from src.agents.scripted import ScriptedPolicy
from src.agents.test_eval import (across_runs, compare_b_vs_a, compare_messages, episode_summary,
                                  evaluate_reference, evaluate_run, one_sample_t, t_cdf, t_quantile, welch)
from src.envs.core import CoreConfig
from src.envs.observations import MessageEnv

SEEDS = tuple(VALIDATION_SEEDS[:2])


# ----------------------------------------------------------------------------- seeds
def test_test_seeds_are_in_range_and_disjoint():
    assert tuple(TEST_SEEDS) == tuple(range(20000, 20100))
    others = set(VALIDATION_SEEDS) | set(range(30000, 30020)) | set(range(40000, 41200))
    assert not set(TEST_SEEDS) & others
    assert min(training_episode_seed(r, 0) for r in range(5)) > max(TEST_SEEDS)


# ----------------------------------------------------------------------------- t distribution
@pytest.mark.parametrize("df,q", [(1, 12.706205), (2, 4.302653), (4, 2.776445), (9, 2.262157),
                                  (30, 2.042272), (99, 1.984217)])
def test_t_quantile_matches_tables(df, q):
    assert t_quantile(0.975, df) == pytest.approx(q, abs=1e-5)
    assert t_cdf(q, df) == pytest.approx(0.975, abs=1e-7)
    assert t_quantile(0.025, df) == pytest.approx(-q, abs=1e-5)


def test_t_quantile_large_df_is_normal():
    assert t_quantile(0.975, 1e7) == pytest.approx(1.959964, abs=1e-5)


def test_welch_textbook_example():
    w = welch([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])  # y - x
    assert w["diff"] == pytest.approx(3.0)
    assert w["t"] == pytest.approx(1.897367, abs=1e-6)
    assert w["df"] == pytest.approx(5.882353, abs=1e-6)
    assert w["p"] == pytest.approx(0.1075312, abs=1e-6)
    half = t_quantile(0.975, w["df"]) * w["se"]
    assert w["ci"] == pytest.approx((3.0 - half, 3.0 + half))


def test_one_sample_t_example():
    r = one_sample_t([1, 2, 3])
    assert r["mean"] == 2 and r["sd"] == pytest.approx(1.0) and r["df"] == 2
    assert r["t"] == pytest.approx(2 * math.sqrt(3))
    assert r["p"] == pytest.approx(0.0741799, abs=1e-6)
    assert r["ci"] == pytest.approx((2 - 4.302653 / math.sqrt(3), 2 + 4.302653 / math.sqrt(3)), abs=1e-5)


def test_one_sample_t_zero_variance():
    assert one_sample_t([0, 0, 0])["p"] == 1.0
    assert one_sample_t([1, 1])["p"] == 0.0


# ----------------------------------------------------------------------------- model evaluation
def _tiny_run(tmp_path, messages: bool) -> str:
    cfg = IPPOConfig(messages=messages, run_seed=3, total_steps=100, horizon=100, episodes_per_update=1,
                     eval_interval=0)
    out = str(tmp_path / ("B" if messages else "A"))
    IPPOTrainer(cfg, out_dir=out).train(verbose=False)
    return out


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("runs")
    return {"A": _tiny_run(tmp, False), "B": _tiny_run(tmp, True)}


def _by_seed(records):
    return {r["seed"]: r for r in records}


@pytest.mark.parametrize("cond", ["A", "B"])
def test_evaluate_run_modes_and_metadata(runs, cond):
    e = evaluate_run(runs[cond], SEEDS)
    assert e["condition"] == cond and e["run_seed"] == 3 and e["steps"] == 100
    expected = {"sample", "greedy"} | ({"sample_nomsg"} if cond == "B" else set())
    assert set(e["modes"]) == expected
    for recs in e["modes"].values():
        assert [r["seed"] for r in recs] == list(SEEDS)


@pytest.mark.parametrize("cond", ["A", "B"])
def test_evaluate_run_equals_d225_evaluate_and_is_deterministic(runs, cond):
    e1, e2 = evaluate_run(runs[cond], SEEDS), evaluate_run(runs[cond], SEEDS)
    policy, cfg = load_policy(os.path.join(runs[cond], "final.pt"))
    direct = evaluate(make_env(cfg), policy, SEEDS, greedy=False)
    for a, b, c in zip(e1["modes"]["sample"], e2["modes"]["sample"], direct):
        assert a["deliveries"] == b["deliveries"] == c["deliveries"]
        assert a["decisions"] == b["decisions"] == c["decisions"]


def test_evaluate_run_episode_order_does_not_matter(runs):
    fwd = evaluate_run(runs["B"], SEEDS)
    rev = evaluate_run(runs["B"], tuple(reversed(SEEDS)))
    for mode in fwd["modes"]:
        f, r = _by_seed(fwd["modes"][mode]), _by_seed(rev["modes"][mode])
        for s in SEEDS:
            assert f[s]["deliveries"] == r[s]["deliveries"]
            assert f[s]["decisions"] == r[s]["decisions"]


def test_nomsg_column_uses_the_no_message_env(runs):
    policy, cfg = load_policy(os.path.join(runs["B"], "final.pt"))
    assert cfg.messages
    e = evaluate_run(runs["B"], SEEDS)
    direct = evaluate(make_env(IPPOConfig(**{**cfg.__dict__, "messages": False})), policy, SEEDS, greedy=False)
    assert [r["decisions"] for r in e["modes"]["sample_nomsg"]] == [r["decisions"] for r in direct]


def test_evaluate_run_refuses_a_checkpoint_before_the_budget(runs, tmp_path):
    ck = torch.load(os.path.join(runs["A"], "final.pt"), weights_only=False)
    ck["steps"] = 0
    d = tmp_path / "early"
    d.mkdir()
    torch.save(ck, d / "final.pt")
    with pytest.raises(ValueError, match="budget"):
        evaluate_run(str(d), SEEDS)


# ----------------------------------------------------------------------------- references
@pytest.mark.parametrize("name,messages", [("scripted-A", False), ("scripted-B", True)])
def test_scripted_references_match_run_episode(name, messages):
    recs = evaluate_reference(name, [30000])
    env = MessageEnv(messages=messages, config=CoreConfig(n_requests=2, horizon=500), wait_steps=8)
    direct = run_episode(env, ScriptedPolicy.from_env(env, messages).act, 30000)
    assert recs[0]["seed"] == 30000
    assert recs[0]["deliveries"] == direct["deliveries"]
    assert recs[0]["decisions"] == direct["decisions"]


def test_heuristic_reference_matches_run_heuristic_episode():
    recs = evaluate_reference("heuristic", [30000])
    direct = run_heuristic_episode(30000, CoreConfig(n_requests=2, horizon=500))
    assert recs[0]["deliveries"] == direct["deliveries"]
    assert recs[0]["L_full"] == direct["L_full"]


def test_unknown_reference_raises():
    with pytest.raises(ValueError):
        evaluate_reference("oracle", [30000])


# ----------------------------------------------------------------------------- summaries and comparisons
def test_episode_summary_pools_duplicates_and_skips_none():
    recs = [dict(deliveries=10, waiting_per_delivery=None, duplicate_choices=1, request_choices=4),
            dict(deliveries=12, waiting_per_delivery=40.0, duplicate_choices=3, request_choices=6)]
    s = episode_summary(recs)
    assert s["deliveries"]["mean"] == 11 and s["deliveries"]["sd"] == pytest.approx(math.sqrt(2))
    assert s["waiting_per_delivery"] == dict(mean=40.0, sd=0.0, n=1)
    assert s["duplicate_fraction"]["mean"] == pytest.approx(0.4)  # (1 + 3) / (4 + 6), not mean(0.25, 0.5)
    assert s["episodes"] == 2


def test_across_runs_uses_run_means():
    sums = [episode_summary([dict(deliveries=d)]) for d in (8.0, 9.0, 10.0)]
    a = across_runs(sums)
    assert a["deliveries"]["mean"] == 9.0 and a["deliveries"]["sd"] == pytest.approx(1.0) and a["runs"] == 3


def _fake_eval(cond, run_seed, sample, nomsg=None):
    modes = {"sample": [dict(seed=20000 + k, deliveries=v) for k, v in enumerate(sample)]}
    if nomsg is not None:
        modes["sample_nomsg"] = [dict(seed=20000 + k, deliveries=v) for k, v in enumerate(nomsg)]
    return dict(run=f"{cond}_seed{run_seed}", condition=cond, run_seed=run_seed, modes=modes)


def test_compare_b_vs_a_welch_and_paired():
    rng = np.random.default_rng(0)
    a_eps = {s: rng.integers(5, 12, size=4) for s in range(5)}
    b_eps = {s: rng.integers(6, 13, size=4) for s in range(5)}
    evals = [_fake_eval("A", s, a_eps[s]) for s in range(5)] + [_fake_eval("B", s, b_eps[s]) for s in range(5)]
    c = compare_b_vs_a(evals)
    a = [float(np.mean(a_eps[s])) for s in range(5)]
    b = [float(np.mean(b_eps[s])) for s in range(5)]
    assert c["A"] == dict(enumerate(a)) and c["B"] == dict(enumerate(b))
    assert c["welch"] == welch(a, b)
    assert c["paired_by_seed"]["mean"] == pytest.approx(np.mean(np.subtract(b, a)))
    assert c["paired_by_seed"]["ci"] == one_sample_t(np.subtract(b, a))["ci"]


def test_compare_b_vs_a_rejects_a_duplicate_run_seed():
    evals = [_fake_eval("A", 0, [1, 2]), _fake_eval("A", 0, [3, 4])]
    with pytest.raises(ValueError, match="twice"):
        compare_b_vs_a(evals)


def test_compare_messages_pairs_per_episode_and_combines_seed_means():
    evals = [_fake_eval("A", 0, [9, 9, 9]),  # ignored
             _fake_eval("B", 0, [10, 8, 9], nomsg=[9, 8, 7]),  # d = 1, 0, 2
             _fake_eval("B", 1, [7, 7, 7], nomsg=[7, 8, 6])]  # d = 0, -1, 1
    c = compare_messages(evals)
    assert c["per_seed"][0]["mean"] == pytest.approx(1.0)
    assert c["per_seed"][0]["ci"] == one_sample_t([1, 0, 2])["ci"]
    assert c["per_seed"][1]["mean"] == pytest.approx(0.0)
    assert c["combined"]["mean"] == pytest.approx(0.5) and c["combined"]["df"] == 1
    assert c["combined"]["ci"] == one_sample_t([1.0, 0.0])["ci"]


def test_compare_messages_requires_the_same_episodes():
    bad = _fake_eval("B", 0, [1, 2, 3], nomsg=[1, 2])
    with pytest.raises(ValueError, match="differ"):
        compare_messages([bad])
