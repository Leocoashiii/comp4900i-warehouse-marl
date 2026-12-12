"""Centralized TA-RWARE heuristic as a reference policy, logged with our metrics (Report §3.4, references). It wraps
`reset` and `step` on the env instance for one episode (nothing under external/ is edited). The heuristic reads
every agent's full state, so it is an operational reference, not matched information."""

import time
from typing import Dict

from tarware.heuristic import heuristic_episode

from src.envs.core import CoreConfig, WarehouseCore
from src.envs.metrics import EpisodeTracker
from src.envs.status import PhaseTracker


def run_heuristic_episode(seed: int, config: CoreConfig = CoreConfig()) -> Dict:
    core = WarehouseCore(config)
    raw = core.raw
    phases = PhaseTracker(core)
    tracker = EpisodeTracker(core)
    orig_reset, orig_step = raw.reset, raw.step

    def reset(*args, **kwargs):
        out = orig_reset(*args, **kwargs)
        phases.reset()
        tracker.reset()
        return out

    def step(actions):
        out = orig_step(actions)
        tracker.observe(out[4], phases.update())
        return out

    raw.reset, raw.step = reset, step
    try:
        t0 = time.perf_counter()
        infos, _, _ = heuristic_episode(raw, render=False, seed=seed)
        wall = time.perf_counter() - t0
    finally:
        del raw.reset, raw.step  # back to the class methods
    summary = tracker.summary()
    assert summary["steps"] == len(infos) == config.horizon
    assert summary["deliveries"] == sum(int(i["shelf_deliveries"]) for i in infos)
    summary["wall_time"] = wall
    summary["steps_per_sec"] = summary["steps"] / wall
    return summary
