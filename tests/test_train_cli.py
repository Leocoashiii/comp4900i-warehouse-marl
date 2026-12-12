"""Tests for the tuning flags of scripts/train_ippo.py (--lr, --actor-out-gain, --episodes-per-update): the defaults
give exactly the default configuration, and the flags apply identically to A and B."""

import importlib.util
import json
import os
from dataclasses import asdict

import numpy as np
import pytest
import torch

from src.agents.ippo import IPPOConfig, IPPOTrainer, load_policy
from src.agents.networks import DEFAULT_GAIN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_script():
    spec = importlib.util.spec_from_file_location("train_ippo", os.path.join(ROOT, "scripts", "train_ippo.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


train_ippo = _load_script()


@pytest.mark.parametrize("condition", ["A", "B"])
def test_no_flags_give_the_default_config(condition):
    args = train_ippo.parse_args(["--condition", condition, "--run-seed", "3", "--steps", "2000000"])
    cfg = train_ippo.build_config(args)
    expected = IPPOConfig(messages=condition == "B", run_seed=3, total_steps=2_000_000, eval_interval=100_000)
    assert cfg == expected
    assert (cfg.lr, cfg.actor_out_gain, cfg.episodes_per_update) == (3e-4, DEFAULT_GAIN, 10)
    assert DEFAULT_GAIN == float(np.sqrt(2))
    assert train_ippo.default_out(args) == os.path.join("results", "ippo", f"{condition}_seed3_2000000")


@pytest.mark.parametrize("condition", ["A", "B"])
def test_flags_set_only_their_fields(condition):
    argv = ["--condition", condition, "--run-seed", "99", "--lr", "1e-3", "--actor-out-gain", "0.01",
            "--episodes-per-update", "20"]
    cfg = train_ippo.build_config(train_ippo.parse_args(argv))
    base = train_ippo.build_config(train_ippo.parse_args(argv[:4]))
    da, db = asdict(cfg), asdict(base)
    assert {k for k in da if da[k] != db[k]} == {"lr", "actor_out_gain", "episodes_per_update"}
    assert (cfg.lr, cfg.actor_out_gain, cfg.episodes_per_update) == (1e-3, 0.01, 20)
    assert cfg.total_steps == 1_000_000 and cfg.eval_interval == 100_000  # 20 episodes = 10^4 steps divides both


def test_a_and_b_get_the_same_tuning():
    flags = ["--run-seed", "99", "--lr", "1e-3", "--actor-out-gain", "0.01", "--episodes-per-update", "20"]
    a = asdict(train_ippo.build_config(train_ippo.parse_args(["--condition", "A", *flags])))
    b = asdict(train_ippo.build_config(train_ippo.parse_args(["--condition", "B", *flags])))
    assert {k for k in a if a[k] != b[k]} == {"messages"}


@pytest.mark.parametrize("condition", ["A", "B"])
def test_flags_reach_the_trainer(condition, tmp_path):
    out = tmp_path / "run"
    train_ippo.main(["--condition", condition, "--run-seed", "99", "--steps", "10000", "--eval-interval", "0",
                     "--lr", "1e-3", "--actor-out-gain", "0.01", "--episodes-per-update", "20", "--out", str(out)])
    saved = json.loads((out / "config.json").read_text())
    assert (saved["lr"], saved["actor_out_gain"], saved["episodes_per_update"]) == (1e-3, 0.01, 20)
    assert saved["condition"] == condition
    policy, cfg = load_policy(str(out / "final.pt"))
    assert cfg.actor_out_gain == 0.01 and cfg.lr == 1e-3 and cfg.episodes_per_update == 20
    rows = (out / "train.csv").read_text().strip().splitlines()
    assert len(rows) == 2  # header + one update of 20 episodes = 10^4 steps
    tr = IPPOTrainer(cfg)
    assert all(g["lr"] == 1e-3 for o in tr.optimizers.values() for g in o.param_groups)


def test_old_checkpoint_without_the_new_field_loads_with_the_default(tmp_path):
    cfg = IPPOConfig(total_steps=5000, eval_interval=0, eval_seeds=(10000,))
    tr = IPPOTrainer(cfg)
    path = str(tmp_path / "old.pt")
    tr.save(path)
    ck = torch.load(path, weights_only=False)
    del ck["config"]["actor_out_gain"]  # older checkpoints without this field
    torch.save(ck, path)
    policy, cfg2 = load_policy(path)
    assert cfg2.actor_out_gain == DEFAULT_GAIN
    s1, s2 = tr.policy.state_dict(), policy.state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)


def test_existing_out_folder_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        train_ippo.main(["--condition", "A", "--run-seed", "0", "--out", str(tmp_path)])
