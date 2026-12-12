"""Tests for per-receiver message masking (ReceiverMutedEnv, evaluate_muted, comparisons, scripts/evaluate_p2.py;
Report §4.4)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.agents.ippo import TEST_SEEDS, VALIDATION_SEEDS, IPPOConfig, IPPOTrainer, _jsonable, evaluate, load_policy, make_env
from src.agents.scripted import ScriptedPolicy
from src.agents.test_eval import (MUTE_MODES, ReceiverMutedEnv, compare_messages, compare_paired, contrast,
                                  receiver_reading, evaluate_muted, evaluate_run, muted_receivers, one_sample_t)
from src.envs.core import CoreConfig
from src.envs.observations import MessageEnv

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(VALIDATION_SEEDS[:2])
CFG = CoreConfig(n_requests=2, horizon=150)


# ----------------------------------------------------------------------------- the muted env
def _trace(env, seed):
    """One full episode with scripted-A actions (scripted-A ignores messages, so the actions, and hence the env
    dynamics, are the same in every env). Returns per step: (returned obs, need, masks, obs(i) of every agent).
    Episodes run one env at a time: the env draws requests from the global numpy RNG, so stepping two envs
    in lockstep would interleave that RNG and make them diverge."""
    pol = ScriptedPolicy.from_env(env, False)
    obs, need = env.reset(seed)
    out = []
    while True:
        masks = {i: env.mask(i) for i in need}
        out.append((obs, tuple(need), masks, [env.obs(j) for j in range(env.n_agents)]))
        obs, _, truncated, _, need = env.step({i: int(pol.act(obs[i], masks[i])) for i in need})
        if truncated:
            out.append((obs, tuple(need), {}, [env.obs(j) for j in range(env.n_agents)]))
            return out


def _lockstep(envs, seed):
    """Traces of several envs on the same episode, step by step; checks that need and masks agree."""
    traces = [_trace(e, seed) for e in envs]
    assert len({len(t) for t in traces}) == 1
    for steps in zip(*traces):
        assert all(s[1] == steps[0][1] for s in steps)
        for s in steps[1:]:
            assert s[2].keys() == steps[0][2].keys()
            assert all(np.array_equal(s[2][i], steps[0][2][i]) for i in s[2])
        yield [s[0] for s in steps], [s[3] for s in steps]


@pytest.mark.parametrize("muted", [(2,), (0, 1), (1,)])
def test_muted_receivers_see_missing_slots_others_see_b(muted):
    b = MessageEnv(messages=True, config=CFG)
    a = MessageEnv(messages=False, config=CFG)
    m = ReceiverMutedEnv(muted, config=CFG)
    msg = b.layout["messages"]
    n_steps, saw_message = 0, False
    for (ob, oa, om), (allb, alla, allm) in _lockstep([b, a, m], 30000):
        n_steps += 1
        for i in ob:
            if i in muted:
                assert np.array_equal(om[i], oa[i])  # exactly A's input for this receiver
                same_outside = np.ones(b.obs_size, bool)
                same_outside[msg] = False
                assert np.array_equal(om[i][same_outside], ob[i][same_outside])
            else:
                assert np.array_equal(om[i], ob[i])  # unmuted receivers: exactly B
            saw_message |= bool(np.any(ob[i][msg] != oa[i][msg]))
        for i in range(b.n_agents):  # obs(i) at any time, every agent
            if i in muted:
                assert np.array_equal(allm[i], alla[i])
            else:
                assert np.array_equal(allm[i], allb[i])
    assert n_steps > 10 and saw_message  # the check is not vacuous


def test_muting_every_receiver_equals_the_no_message_env():
    a = MessageEnv(messages=False, config=CFG)
    m = ReceiverMutedEnv((0, 1, 2), config=CFG)
    for (oa, om), (alla, allm) in _lockstep([a, m], 30001):
        assert oa.keys() == om.keys()
        for i in oa:
            assert np.array_equal(oa[i], om[i])
        for x, y in zip(alla, allm):
            assert np.array_equal(x, y)


@pytest.mark.parametrize("bad", [(), (3,), (-1,), (0, 5)])
def test_invalid_muted_sets_raise(bad):
    with pytest.raises(ValueError, match="subset"):
        ReceiverMutedEnv(bad, config=CFG)


def test_mute_modes_map_picker_and_carriers():
    env = MessageEnv(messages=True, config=CFG)
    assert env.n_carriers == 2 and env.n_agents == 3
    assert muted_receivers(env) == {"sample_mute_picker": (2,), "sample_mute_carriers": (0, 1)}
    assert tuple(muted_receivers(env)) == MUTE_MODES


# ----------------------------------------------------------------------------- evaluation of a model
def _tiny_run(tmp_path, messages: bool) -> str:
    cfg = IPPOConfig(messages=messages, run_seed=3, total_steps=100, horizon=100, episodes_per_update=1,
                     eval_interval=0)
    out = str(tmp_path / ("B_seed3" if messages else "A_seed3"))
    IPPOTrainer(cfg, out_dir=out).train(verbose=False)
    return out


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p2runs")
    return {"A": _tiny_run(tmp, False), "B": _tiny_run(tmp, True)}


def test_evaluate_muted_modes_sample_and_determinism(runs):
    e1, e2 = evaluate_muted(runs["B"], SEEDS), evaluate_muted(runs["B"], SEEDS)
    assert set(e1["modes"]) == {"sample", *MUTE_MODES}
    assert e1["condition"] == "B" and e1["run_seed"] == 3
    ref = evaluate_run(runs["B"], SEEDS)
    for mode in e1["modes"]:
        assert [r["seed"] for r in e1["modes"][mode]] == list(SEEDS)
        for x, y in zip(e1["modes"][mode], e2["modes"][mode]):
            assert x["deliveries"] == y["deliveries"] and x["decisions"] == y["decisions"]
    for x, y in zip(e1["modes"]["sample"], ref["modes"]["sample"]):  # same `sample` as the stored records
        assert x["deliveries"] == y["deliveries"] and x["decisions"] == y["decisions"]


def test_evaluate_muted_columns_use_the_muted_env(runs):
    policy, cfg = load_policy(os.path.join(runs["B"], "final.pt"))
    e = evaluate_muted(runs["B"], SEEDS)
    for mode, muted in muted_receivers(make_env(cfg)).items():
        env = ReceiverMutedEnv(muted, config=cfg.core_config(), wait_steps=cfg.wait_steps)
        direct = evaluate(env, policy, SEEDS, greedy=False)
        assert [r["decisions"] for r in e["modes"][mode]] == [r["decisions"] for r in direct]


def test_evaluate_muted_refuses_condition_a(runs):
    with pytest.raises(ValueError, match="condition B"):
        evaluate_muted(runs["A"], SEEDS)


# ----------------------------------------------------------------------------- comparisons
def _fake(run_seed, **modes):
    return dict(run=f"B_seed{run_seed}", condition="B", run_seed=run_seed,
                modes={m: [dict(seed=20000 + k, deliveries=v) for k, v in enumerate(vals)] for m, vals in modes.items()})


def test_compare_paired_matches_compare_messages_and_main_method():
    evals = [_fake(0, sample=[10, 8, 9], sample_nomsg=[9, 8, 7], sample_mute_picker=[8, 8, 8]),
             _fake(1, sample=[7, 7, 7], sample_nomsg=[7, 8, 6], sample_mute_picker=[7, 6, 5]),
             dict(run="A_seed0", condition="A", run_seed=0, modes={})]  # ignored
    assert compare_paired(evals, "sample_nomsg") == compare_messages(evals)
    c = compare_paired(evals, "sample_mute_picker")
    assert c["per_seed"][0]["ci"] == one_sample_t([2, 0, 1])["ci"]
    assert c["per_seed"][1]["mean"] == pytest.approx(1.0)
    assert c["combined"]["mean"] == pytest.approx(1.0) and c["combined"]["df"] == 1


def test_compare_paired_rejects_mismatched_episodes_and_duplicate_seeds():
    with pytest.raises(ValueError, match="differ"):
        compare_paired([_fake(0, sample=[1, 2, 3], sample_mute_picker=[1, 2])], "sample_mute_picker")
    two = [_fake(0, sample=[1, 2], sample_mute_picker=[1, 2])] * 2
    with pytest.raises(ValueError, match="twice"):
        compare_paired(two, "sample_mute_picker")


def test_contrast_is_picker_minus_carriers_per_seed():
    evals = [_fake(0, sample=[10, 10], sample_mute_picker=[8, 9], sample_mute_carriers=[10, 9]),   # 1.5 - 0.5
             _fake(1, sample=[9, 9], sample_mute_picker=[9, 7], sample_mute_carriers=[9, 9]),      # 1.0 - 0.0
             _fake(2, sample=[8, 8], sample_mute_picker=[6, 6], sample_mute_carriers=[8, 7])]      # 2.0 - 0.5
    p = compare_paired(evals, "sample_mute_picker")
    c = compare_paired(evals, "sample_mute_carriers")
    con = contrast(p, c)
    assert con["per_seed"] == pytest.approx({0: 1.0, 1: 1.0, 2: 1.5})
    assert con["combined"]["ci"] == one_sample_t([1.0, 1.0, 1.5])["ci"]
    with pytest.raises(ValueError, match="different run seeds"):
        contrast(p, compare_paired(evals[:2], "sample_mute_carriers"))


def _cmp(lo, hi):
    return dict(combined=dict(ci=(lo, hi)))


@pytest.mark.parametrize("picker,con,expected", [
    ((0.2, 1.0), (0.1, 0.9), "supports"),
    ((-0.1, 1.0), (0.1, 0.9), "inconclusive"),   # picker CI contains 0
    ((0.2, 1.0), (-0.1, 0.9), "inconclusive"),   # contrast CI contains 0
    ((0.2, 1.0), (-0.9, -0.1), "contradicts"),
    ((-0.1, 0.3), (-0.9, -0.1), "contradicts"),
])
def test_receiver_reading_rule(picker, con, expected):
    assert receiver_reading(_cmp(*picker), _cmp(*con)) == expected


# ----------------------------------------------------------------------------- the script, end to end
def _store_test_records(runs, test_dir):
    """Fake evaluate_test.py output for the tiny runs on the first 2 test seeds (the script uses TEST_SEEDS[:n]): the records
    evaluate_run writes, in the form scripts/evaluate_test.py stores them."""
    for d in runs.values():
        e = evaluate_run(d, TEST_SEEDS[:2])
        p = Path(test_dir) / "runs" / f"{e['run']}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            for m, recs in e["modes"].items():
                for r in recs:
                    f.write(json.dumps(_jsonable({"mode": m, **r})) + "\n")


def _run_script(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_p2.py"), *args], cwd=ROOT,
                          capture_output=True, text=True)


def test_script_end_to_end_and_refuses_overwrite(runs, tmp_path):
    test_dir, out = tmp_path / "test", tmp_path / "p2"
    _store_test_records(runs, test_dir)
    runs_root = str(Path(runs["B"]).parent)  # holds the A and the B run; A must be skipped
    r = _run_script("--runs", runs_root, "--test", str(test_dir), "--out", str(out), "--n-seeds", "2")
    assert r.returncode == 0, r.stderr
    s = json.loads((out / "summary.json").read_text())
    assert s["runs"] == ["B_seed3"]
    assert set(s["comparisons"]) == set(MUTE_MODES)
    assert set(s["table"]) == {"IPPO-B sample", "IPPO-B sample_mute_picker", "IPPO-B sample_mute_carriers",
                               "IPPO-B sample_nomsg"}
    modes = {json.loads(l)["mode"] for l in (out / "runs" / "B_seed3.jsonl").read_text().splitlines()}
    assert modes == {"sample", *MUTE_MODES}
    assert (out / "summary.md").exists() and (out / "commit.txt").exists()
    again = _run_script("--runs", runs_root, "--test", str(test_dir), "--out", str(out), "--n-seeds", "2")
    assert again.returncode != 0 and "already exists" in again.stderr


def test_script_stops_when_sample_differs_from_the_stored_records(runs, tmp_path):
    test_dir = tmp_path / "test"
    _store_test_records(runs, test_dir)
    p = test_dir / "runs" / "B_seed3.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    for r in rows:
        if r["mode"] == "sample":
            r["deliveries"] += 1
            break
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    r = _run_script("--runs", str(Path(runs["B"]).parent), "--test", str(test_dir), "--out", str(tmp_path / "p2"),
                    "--n-seeds", "2")
    assert r.returncode != 0 and "Stopping." in r.stderr
