"""Tests for the E1/E2 test evaluation (Report §4.5-4.6): reading rule, curve change, checks, and
scripts/evaluate_d32.py end to end on tiny runs."""
import csv
import importlib.util
import json
import os
import shutil

import numpy as np
import pytest

from src.agents.d32_eval import (E1_READINGS, CheckFailed, curve_change, curve_windows, e1_reading, evaluate_model,
                                 points_table)
from src.agents.ippo import IPPOConfig, IPPOTrainer, _jsonable
from src.agents.test_eval import evaluate_run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ----------------------------------------------------------------------------- E1 reading
@pytest.mark.parametrize("x, y, key", [
    ((0.2, 1.0), (-0.3, 0.4), "critic"),
    ((-0.3, 0.4), (0.2, 1.0), "actor"),
    ((0.2, 1.0), (0.1, 0.9), "both"),
    ((-0.3, 0.4), (-0.2, 0.5), "inconclusive"),
    ((-1.0, -0.2), (0.2, 1.0), "inconclusive"),  # IPPO-B - E1 below 0: anything else
    ((0.2, 1.0), (-1.0, -0.1), "inconclusive"),  # E1 - IPPO-A below 0
])
def test_e1_reading(x, y, key):
    r = e1_reading({"ci": x}, {"ci": y})
    assert r["key"] == key and r["reading"] == E1_READINGS[key]


def test_e1_reading_rounds_bounds_to_6_decimals():
    r = e1_reading({"ci": (4e-7, 1.0)}, {"ci": (-0.5, 0.5)})  # 4e-7 rounds to 0.0: contains 0, not above 0
    assert not r["b_minus_e1_above_0"] and r["b_minus_e1_contains_0"] and r["key"] == "inconclusive"
    assert e1_reading({"ci": (6e-7, 1.0)}, {"ci": (-0.5, 0.5)})["key"] == "critic"


# ----------------------------------------------------------------------------- curve change
def e2_config(**kw):
    return IPPOConfig(total_steps=20_000_000, late_eval_interval=500_000, late_eval_from=2_000_000,
                      checkpoint_steps=(2_000_000, 5_000_000, 10_000_000, 20_000_000), **kw)


def test_curve_windows_are_the_d32_points():
    early, late = curve_windows(e2_config())
    assert early == (1_500_000, 1_600_000, 1_700_000, 1_800_000, 1_900_000, 2_000_000)
    assert late == (19_000_000, 19_500_000, 20_000_000)
    with pytest.raises(ValueError):
        curve_windows(IPPOConfig())  # no late schedule


def test_curve_change_by_hand(tmp_path):
    cfg = e2_config()
    steps = list(range(0, 2_000_001, 100_000)) + list(range(2_500_000, 20_000_001, 500_000))
    path = tmp_path / "eval.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["steps", "sample/deliveries_mean"])
        for s in steps:
            w.writerow([s, s / 1e6])
    c = curve_change(str(path), cfg)
    assert c["early"] == pytest.approx(np.mean([1.5, 1.6, 1.7, 1.8, 1.9, 2.0]))
    assert c["late"] == pytest.approx(19.5)
    assert c["change"] == pytest.approx(19.5 - 1.75)
    rows = path.read_text().splitlines()
    path.write_text("\n".join(r for r in rows if not r.startswith("19500000,")) + "\n")
    with pytest.raises(CheckFailed, match="missing"):
        curve_change(str(path), cfg)


def test_points_table():
    ev = [dict(learner="IPPO", condition=c, steps=p, modes={"sample": [{"deliveries": d}, {"deliveries": d + 2}]})
          for c, p, d in (("A", 1, 1.0), ("A", 1, 3.0), ("B", 2, 5.0))]
    t = points_table(ev)
    assert t["IPPO-A"][1]["mean"] == pytest.approx(3.0) and t["IPPO-A"][1]["n"] == 2
    assert t["IPPO-B"][2]["mean"] == pytest.approx(6.0)


# ----------------------------------------------------------------------------- tiny runs
H, EPU = 100, 2  # 200 joint steps per update
SHORT, LONG = 1200, 2000  # "2M" and "L_E2" of the tiny runs
BASE = dict(horizon=H, episodes_per_update=EPU, eval_interval=200, eval_seeds=(10000,))
E2 = dict(late_eval_interval=400, late_eval_from=SHORT, checkpoint_steps=(SHORT, LONG))
SEEDS = (0, 1)


def _write_records(path, e):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for m, recs in e["modes"].items():
            for r in recs:
                f.write(json.dumps(_jsonable({"mode": m, **r})) + "\n")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Short runs (IPPO, MAPPO: 1200 steps, as the stored 2M runs, with test records), E2 runs (2000 steps, checkpoints
    at 1200 and 2000, late validation schedule) and E1 runs (1200 steps), run seeds 0 and 1."""
    root = tmp_path_factory.mktemp("d32")
    for algo, critic, test in (("ippo", "local", "test"), ("mappo", "state", "mappo_test")):
        for c in "AB":
            for s in SEEDS:
                short = root / algo / f"{c}_seed{s}_{SHORT}"
                IPPOTrainer(IPPOConfig(critic=critic, messages=c == "B", run_seed=s, total_steps=SHORT, **BASE),
                            out_dir=str(short)).train(verbose=False)
                _write_records(root / test / "runs" / f"{c}_seed{s}_{SHORT}.jsonl", evaluate_run(str(short), (20000, 20001)))
                IPPOTrainer(IPPOConfig(critic=critic, messages=c == "B", run_seed=s, total_steps=LONG, **BASE, **E2),
                            out_dir=str(root / "e2" / algo / f"{c}_seed{s}_{LONG}")).train(verbose=False)
    for s in SEEDS:
        IPPOTrainer(IPPOConfig(critic="local_nomsg", messages=True, run_seed=s, total_steps=SHORT, **BASE),
                    out_dir=str(root / "e1" / f"B_seed{s}_{SHORT}")).train(verbose=False)
    return root


def _load_script():
    spec = importlib.util.spec_from_file_location("evaluate_d32", os.path.join(ROOT, "scripts", "evaluate_d32.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _argv(root, part, out, **kw):
    a = ["--part", part, "--e1", str(root / "e1"), "--e2", str(root / kw.get("e2", "e2")),
         "--ippo-test", str(kw.get("ippo_test", root / "test")), "--mappo-test", str(root / "mappo_test"),
         "--ev-ref", "", "--out", str(out), "--points", f"{SHORT},{LONG}", "--check-point", str(SHORT),
         "--n-seeds", "2", "--n-val", "1", "--workers", str(kw.get("workers", 1)), "--allow-dirty"]
    return a


def test_evaluate_model_checks_steps_and_config(tiny):
    path = str(tiny / "e2" / "ippo" / f"A_seed0_{LONG}" / "checkpoints" / f"step_{SHORT:08d}.pt")
    with pytest.raises(CheckFailed, match="saved at step"):
        evaluate_model(path, (20000,), LONG, {})
    with pytest.raises(CheckFailed, match="critic"):
        evaluate_model(path, (20000,), SHORT, dict(critic="state"))
    e = evaluate_model(path, (20000,), SHORT, dict(critic="local", messages=False, run_seed=0))
    assert set(e["modes"]) == {"sample", "greedy"} and e["learner"] == "IPPO" and e["steps"] == SHORT


def test_e2_end_to_end(tiny, tmp_path):
    mod = _load_script()
    out = tmp_path / "e2_test"
    mod.main(_argv(tiny, "e2", out, workers=2))
    s = json.loads((out / "summary.json").read_text())
    assert s["primary_point"] == LONG and s["check_point"] == SHORT
    w = s["primary_ippo_b_vs_a"]
    assert w["welch"]["diff"] == pytest.approx(np.mean(list(w["B"].values())) - np.mean(list(w["A"].values())))
    assert set(s["points_table"]["sample"]) == {"IPPO-A", "IPPO-B", "MAPPO-A", "MAPPO-B"}
    assert set(s["points_table"]["sample_nomsg"]) == {"IPPO-B", "MAPPO-B"}
    assert set(s["per_point"]["MAPPO"]) == {str(SHORT), str(LONG)}
    assert set(s["curve_change"]) == {"IPPO-A", "IPPO-B", "MAPPO-A", "MAPPO-B"}
    assert s["curve_change"]["IPPO-A"]["per_run"]["0"]["late_steps"] == [1200, 1600, 2000]
    assert {"IPPO-A sample", "MAPPO-B sample_nomsg"} <= set(s["table_last"])
    for name in ("commit.txt", "summary.md", f"runs/MAPPO_B_seed1_{LONG}.jsonl", f"choices/IPPO_A_seed0_{SHORT}.jsonl"):
        assert (out / name).is_file(), name
    # the check point reproduces the stored records exactly, every column
    stored = (tiny / "test" / "runs" / f"B_seed1_{SHORT}.jsonl").read_text().splitlines()
    fresh = (out / "runs" / f"IPPO_B_seed1_{SHORT}.jsonl").read_text().splitlines()
    drop = ("wall_time", "steps_per_sec")
    assert [{k: v for k, v in json.loads(x).items() if k not in drop and k in json.loads(y)}
            for x, y in zip(stored, fresh)] == [{k: v for k, v in json.loads(x).items() if k not in drop}
                                                for x in stored]
    assert "Primary E2 comparison" in (out / "summary.md").read_text()
    with pytest.raises(SystemExit):  # never overwrites
        mod.main(_argv(tiny, "e2", out))


def test_e2_workers_do_not_change_results(tiny, tmp_path):
    mod = _load_script()
    jobs = [(str(tiny / "e2" / "mappo" / f"B_seed{s}_{LONG}" / "checkpoints" / f"step_{LONG:08d}.pt"), (20000,), LONG,
             {}) for s in SEEDS]
    one, two = mod.run_pool(jobs, 1), mod.run_pool(jobs, 2)
    strip = ("wall_time", "steps_per_sec")
    for a, b in zip(one, two):
        for m in a["modes"]:
            assert [{k: v for k, v in r.items() if k not in strip} for r in a["modes"][m]] == \
                   [{k: v for k, v in r.items() if k not in strip} for r in b["modes"][m]]
        assert a["choices"] == b["choices"]


def test_e2_stops_if_stored_records_differ(tiny, tmp_path):
    mod = _load_script()
    bad = tmp_path / "bad"
    shutil.copytree(tiny / "test", bad)
    p = bad / "runs" / f"A_seed0_{SHORT}.jsonl"
    lines = p.read_text().splitlines()
    i = next(k for k, x in enumerate(lines) if json.loads(x)["mode"] == "greedy")
    r = json.loads(lines[i])
    r["clashes"] += 1
    lines[i] = json.dumps(r)
    p.write_text("\n".join(lines) + "\n")
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="STOPPED: IPPO-A seed 0"):
        mod.main(_argv(tiny, "e2", out, ippo_test=bad))
    text = (out / "FAILED.txt").read_text()
    assert "greedy" in text and "clashes" in text and not (out / "summary.json").exists()


def test_e2_stops_if_final_is_not_the_last_checkpoint(tiny, tmp_path):
    mod = _load_script()
    shutil.copytree(tiny / "e2", tmp_path / "e2")
    run = tmp_path / "e2" / "ippo" / f"B_seed1_{LONG}"
    shutil.copy(run / "checkpoints" / f"step_{SHORT:08d}.pt", run / "final.pt")
    argv = _argv(tiny, "e2", tmp_path / "out")
    argv[argv.index("--e2") + 1] = str(tmp_path / "e2")
    with pytest.raises(SystemExit, match="final.pt is not the checkpoint"):
        mod.main(argv)


def test_e1_end_to_end(tiny, tmp_path):
    mod = _load_script()
    out = tmp_path / "e1_test"
    mod.main(_argv(tiny, "e1", out))
    s = json.loads((out / "summary.json").read_text())
    assert s["reading"]["reading"] in E1_READINGS.values()
    for key, y, x in (("ippo_b_minus_e1", "IPPO_B", "E1"), ("e1_minus_ippo_a", "E1", "IPPO_A")):
        assert s[key]["welch"]["diff"] == pytest.approx(np.mean(list(s[y].values())) - np.mean(list(s[x].values())))
    assert {"E1 sample", "E1 greedy", "E1 sample_nomsg", "IPPO-A sample (D27)"} <= set(s["table"])
    assert set(s["e1_vs_e1_nomsg"]["per_seed"]) == {"0", "1"}
    assert set(s["explained_variance"]["summary"]) == {"carrier", "picker"}
    assert "Reading (fixed in advance)" in (out / "summary.md").read_text()
    assert (out / f"runs/E1_B_seed0_{SHORT}.jsonl").is_file()


def test_e1_refuses_non_e1_runs(tiny, tmp_path):
    mod = _load_script()
    argv = _argv(tiny, "e1", tmp_path / "out")
    argv[argv.index("--e1") + 1] = str(tiny / "ippo")
    with pytest.raises(SystemExit, match="expected one of"):
        mod.main(argv)
