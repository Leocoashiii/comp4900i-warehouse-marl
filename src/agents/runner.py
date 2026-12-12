"""Runs one episode of a decentralized policy through MessageEnv and collects all metrics (Report §3.4, §4.3).
`act(obs, mask) -> action index` is called only for agents that must decide, with their own observation and mask."""

import time
from typing import Callable, Dict

import numpy as np

from src.envs.metrics import DecisionRecorder, EpisodeTracker
from src.envs.observations import MessageEnv


def run_episode(env: MessageEnv, act: Callable[[np.ndarray, np.ndarray], int], seed: int) -> Dict:
    tracker = EpisodeTracker(env.core)
    recorder = DecisionRecorder(env.dec)
    t0 = time.perf_counter()
    obs, need = env.reset(seed)
    tracker.reset()
    recorder.reset()
    while True:
        decisions = {i: int(act(obs[i], env.mask(i))) for i in need}
        recorder.before_step(decisions)
        obs, _, truncated, info, need = env.step(decisions)
        tracker.observe(info, info["phases"])
        recorder.after_step(info)
        if truncated:
            break
    wall = time.perf_counter() - t0
    out = tracker.summary()
    out.update(recorder.summary())
    out["wall_time"] = wall
    out["steps_per_sec"] = out["steps"] / wall
    return out
