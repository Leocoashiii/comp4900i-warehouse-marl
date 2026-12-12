"""Tests for the MAPPO comparison functions and scripts/evaluate_mappo.py end to end (Report §4.5)."""

import importlib.util
import json
import os
from dataclasses import replace

import numpy as np
import pytest

from src.agents.ippo import IPPOConfig, IPPOTrainer, _jsonable
from src.agents.test_eval import (MAPPO_READINGS, compare_b_vs_a, compare_run_means, criterion_d, cross_learner_delta,
                                  mappo_reading, evaluate_run, welch)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ criterion D and the reading rule
def test_criterion_d():
    ippo = {0: 0.17, 1: 0.18, 2: 0.16, 3: 0.17, 4: 0.19}
    high = {0: 0.50, 1: 0.45, 2: 0.48, 3: 0.52, 4: 0.47}
    d = criterion_d(ippo, high)
    assert d["ci_above_0"] and d["mean_at_least_threshold"] and d["met"]
    assert d["welch"]["diff"] == pytest.approx(np.mean(list(high.values())) - np.mean(list(ippo.values())))
    low = {k: v - 0.2 for k, v in high.items()}  # clearly above IPPO, but below 0.40
    d = criterion_d(ippo, low)
    assert d["ci_above_0"] and not d["mean_at_least_threshold"] and not d["met"]
    noisy = {0: 0.05, 1: 0.95, 2: 0.10, 3: 0.90, 4: 0.50}  # mean 0.50, CI covers 0
    d = criterion_d(ippo, noisy)
    assert not d["ci_above_0"] and d["mean_at_least_threshold"] and not d["met"]


def test_criterion_d_rounds_to_6_decimals():
    ippo = {0: 0.10, 1: 0.11, 2: 0.10}
    just = {0: 0.4 - 4e-7, 1: 0.4 - 4e-7, 2: 0.4 - 4e-7 + 1e-9}  # rounds to 0.400000
    assert criterion_d(ippo, just)["mean_at_least_threshold"]
    below = {k: 0.4 - 6e-7 for k in ippo}  # rounds to 0.399999
    assert not criterion_d(ippo, {**below, 2: below[2] + 1e-9})["mean_at_least_threshold"]


@pytest.mark.parametrize("ci,d_met,want", [((0.2, 1.0), True, "supports"),
                                           ((0.2, 1.0), False, "partial: better, but not through the distance rules"),
                                           ((-0.5, 0.5), True, "partial: distance rule learned, no throughput gain"),
                                           ((-0.5, 0.5), False, "does not support"),
                                           ((0.0, 0.5), True, "partial: distance rule learned, no throughput gain")])
def test_mappo_reading(ci, d_met, want):
    r = mappo_reading(dict(ci=ci), d_met)
    assert r["reading"] == want and want in MAPPO_READINGS.values()
    assert bool(r["notes"]) == (want == "does not support")


def test_mappo_reading_notes_when_mappo_is_worse():
    r = mappo_reading(dict(ci=(-2.0, -0.3)), False)
    assert r["reading"] == "does not support"
    assert any("does not refute" in n for n in r["notes"]) and any("fewer" in n for n in r["notes"])
    r = mappo_reading(dict(ci=(-2.0, -0.3)), True)
    assert r["reading"] == "partial: distance rule learned, no throughput gain" and len(r["notes"]) == 1


# ------------------------------------------------------------------ delta
def test_cross_learner_delta_by_hand():
    ia, ib = [8.0, 8.2, 7.9, 8.1, 7.8], [9.0, 9.1, 9.3, 8.8, 9.2]
    ma, mb = [8.5, 8.7, 8.4, 8.9, 8.6], [9.0, 9.5, 9.2, 9.4, 8.9]
    x = cross_learner_delta(ia, ib, ma, mb)
    v = [np.var(g, ddof=1) / 5 for g in (ia, ib, ma, mb)]
    assert x["delta"] == pytest.approx((np.mean(mb) - np.mean(ma)) - (np.mean(ib) - np.mean(ia)))
    assert x["se"] == pytest.approx(np.sqrt(sum(v)))
    assert x["df"] == pytest.approx(sum(v) ** 2 / sum(vi ** 2 / 4 for vi in v))
    assert x["ci"][0] < x["delta"] < x["ci"][1] and x["n"] == [5, 5, 5, 5]


def test_cross_learner_delta_reduces_to_welch():
    """With constant IPPO cells, delta is MAPPO's B - A (shifted) with exactly Welch's SE, df and CI width."""
    ma, mb = [8.5, 8.7, 8.4, 8.9, 8.6], [9.0, 9.5, 9.2, 9.4, 8.9, 9.1]
    x = cross_learner_delta([8.0] * 5, [9.0] * 5, ma, mb)
    w = welch(ma, mb)
    assert x["delta"] == pytest.approx(w["diff"] - 1.0)
    assert (x["se"], x["df"]) == (pytest.approx(w["se"]), pytest.approx(w["df"]))
    assert x["ci"][1] - x["ci"][0] == pytest.approx(w["ci"][1] - w["ci"][0])
    with pytest.raises(ValueError):
        cross_learner_delta([8.0], [9.0] * 5, ma, mb)


def test_compare_run_means_is_the_main_method():
    evals = [dict(condition=c, run_seed=s, modes={"sample": [{"deliveries": d + s * 0.3}, {"deliveries": d + 1}]})
             for c, d in (("A", 8), ("B", 9)) for s in range(3)]
    full = compare_b_vs_a(evals)
    part = compare_run_means(full["A"], full["B"])
    assert full["welch"] == part["welch"] and full["paired_by_seed"] == part["paired_by_seed"]


# ------------------------------------------------------------------ scripts/evaluate_mappo.py end to end
def _load_script():
    spec = importlib.util.spec_from_file_location("evaluate_mappo", os.path.join(ROOT, "scripts", "evaluate_mappo.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tiny_runs(tmp_path_factory):
    """IPPO and MAPPO runs of 1000 steps (A, B; run seeds 0, 1) and IPPO test records on 2 test seeds."""
    root = tmp_path_factory.mktemp("mappo_eval")
    for algo, critic in (("ippo", "local"), ("mappo", "state")):
        for c in "AB":
            for s in (0, 1):
                cfg = IPPOConfig(critic=critic, messages=c == "B", run_seed=s, total_steps=1000,
                                 episodes_per_update=2, eval_interval=0)
                IPPOTrainer(cfg, out_dir=str(root / algo / f"{c}_seed{s}_1000")).train(verbose=False)
    for d in sorted((root / "ippo").iterdir()):
        e = evaluate_run(str(d), (20000, 20001))
        os.makedirs(root / "test" / "runs", exist_ok=True)
        with open(root / "test" / "runs" / f"{d.name}.jsonl", "w") as f:
            for m, recs in e["modes"].items():
                for r in recs:
                    f.write(json.dumps(_jsonable({"mode": m, **r})) + "\n")
    return root


def _argv(root, out):
    return ["--mappo", str(root / "mappo"), "--ippo", str(root / "ippo"), "--ippo-test", str(root / "test"),
            "--out", str(out), "--n-seeds", "2", "--n-val", "1"]


def test_evaluate_mappo_end_to_end(tiny_runs, tmp_path):
    mod = _load_script()
    out = tmp_path / "mappo_test"
    mod.main(_argv(tiny_runs, out))
    s = json.loads((out / "summary.json").read_text())
    assert s["reading"]["reading"] in MAPPO_READINGS.values()
    assert set(s["explained_variance"]) == {"IPPO-A", "IPPO-B", "MAPPO-A", "MAPPO-B"}
    assert set(s["choice_stats"]) == {"IPPO-A", "MAPPO-A", "scripted-A"}
    assert s["choice_stats"]["scripted-A"]["-"]["deliver"]["hit"] == 1.0
    assert sorted(s["mappo_runs"]) == ["A_seed0_1000", "A_seed1_1000", "B_seed0_1000", "B_seed1_1000"]
    assert {"MAPPO-A sample", "MAPPO-B sample_nomsg", "IPPO-A sample"} <= set(s["table"])
    assert s["comparison_b_deliveries"]["welch"]["diff"] == pytest.approx(
        np.mean(list(s["comparison_b_deliveries"]["MAPPO_A"].values()))
        - np.mean(list(s["comparison_b_deliveries"]["IPPO_A"].values())))
    for name in ("commit.txt", "summary.md", "runs/B_seed1_1000.jsonl", "choices/IPPO_A_seed0_1000.jsonl",
                 "choices/MAPPO_A_seed1_1000.jsonl", "choices/scripted-A.jsonl"):
        assert (out / name).is_file(), name
    assert "Reading (fixed in advance)" in (out / "summary.md").read_text()
    with pytest.raises(SystemExit):  # never overwrites
        mod.main(_argv(tiny_runs, out))


def test_evaluate_mappo_stops_if_ippo_records_differ(tiny_runs, tmp_path):
    """the recomputed IPPO-A `sample` records must equal the stored test records, otherwise stop and report."""
    mod = _load_script()
    bad = tmp_path / "bad"
    (bad / "runs").mkdir(parents=True)
    for p in (tiny_runs / "test" / "runs").iterdir():
        lines = p.read_text().splitlines()
        if p.name == "A_seed1_1000.jsonl":
            r = json.loads(lines[1])
            r["deliveries"] += 1
            lines[1] = json.dumps(r)
        (bad / "runs" / p.name).write_text("\n".join(lines) + "\n")
    out = tmp_path / "out"
    argv = _argv(tiny_runs, out)
    argv[argv.index("--ippo-test") + 1] = str(bad)
    with pytest.raises(SystemExit, match="STOPPED: IPPO-A seed 1"):
        mod.main(argv)
    assert "deliveries" in (out / "FAILED.txt").read_text() and not (out / "summary.json").exists()


def test_evaluate_mappo_checks_the_critic_of_each_run_set(tiny_runs, tmp_path):
    mod = _load_script()
    argv = _argv(tiny_runs, tmp_path / "out")
    argv[argv.index("--mappo") + 1] = str(tiny_runs / "ippo")  # IPPO runs given as MAPPO
    with pytest.raises(SystemExit, match="expected 'state'"):
        mod.main(argv)
