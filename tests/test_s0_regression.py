"""Regression for the default setting (2 carriers + 1 picker; Report §4.1): the pilot episodes must be reproduced exactly.
Values: (seed, deliveries, clashes, waiting_total, sum of L_full, decisions per agent or None for the heuristic)."""

import pytest

from src.agents.heuristic import run_heuristic_episode
from src.agents.runner import run_episode
from src.agents.scripted import ScriptedPolicy
from src.envs.core import CoreConfig
from src.envs.observations import MessageEnv

STORED = {
    ("heuristic", 2): [(30000, 12, 1, 571, 951, None), (30001, 16, 5, 425, 962, None)],
    ("scripted-A", 2): [(30000, 11, 3, 621, 915, [52, 53, 29]), (30001, 13, 2, 596, 891, [52, 53, 35])],
    ("scripted-B", 2): [(30000, 12, 2, 594, 896, [50, 50, 26]), (30001, 14, 2, 554, 927, [52, 48, 30])],
    ("heuristic", 3): [(30000, 12, 2, 557, 894, None), (30001, 13, 1, 572, 951, None)],
    ("scripted-A", 3): [(30000, 11, 8, 629, 903, [50, 50, 34]), (30001, 12, 8, 605, 918, [54, 53, 32])],
    ("scripted-B", 3): [(30000, 12, 2, 603, 962, [51, 53, 29]), (30001, 13, 1, 593, 980, [53, 53, 31])],
}


@pytest.mark.parametrize("policy,R", sorted(STORED))
def test_s0_pilot_episodes_unchanged(policy, R):
    config = CoreConfig(n_requests=R, horizon=500)  # defaults: 2 carriers, 1 picker
    for seed, deliveries, clashes, waiting, l_full_sum, decisions in STORED[(policy, R)]:
        if policy == "heuristic":
            rec = run_heuristic_episode(seed, config)
        else:
            messages = policy == "scripted-B"
            env = MessageEnv(messages=messages, config=config, wait_steps=8)
            rec = run_episode(env, ScriptedPolicy.from_env(env, messages).act, seed)
        got = (seed, rec["deliveries"], rec["clashes"], rec["waiting_total"], sum(rec["L_full"]),
               rec.get("decisions"))
        assert got == (seed, deliveries, clashes, waiting, l_full_sum, decisions)
