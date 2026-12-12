"""Test-only policies for DecisionEnv, using only the mask and public positions. `nearest_policy` is a rough
nearest-target rule for tests; it is not the scripted reference of src/agents/scripted.py."""

import numpy as np

from src.envs.actions import CARRIER, PICKER


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def role_index(env, i):
    return CARRIER if i < env.n_carriers else PICKER


def random_policy(env, i, rng):
    return int(rng.choice(np.flatnonzero(env.mask(i))))


def nearest_policy(env, i, rng=None):
    """Keep waiting at W-step checks; carriers take the nearest valid target; the picker takes the
    valid storage cell nearest to any carrier (the no-message picker rule); wait only if nothing else."""
    c = env.ctl[i]
    if c.w_check:
        return c.target
    role = role_index(env, i)
    m = env.mask(i)
    cells = env.amap.index_to_rowcol[role]
    options = [int(k) for k in np.flatnonzero(m) if k != env.amap.wait(role)]
    if not options:
        return env.amap.wait(role)
    if role == CARRIER:
        me = env.core.agent_rowcol(i)
        return min(options, key=lambda k: (manhattan(cells[k], me), k))
    carriers = [env.core.agent_rowcol(j) for j in range(env.n_carriers)]
    return min(options, key=lambda k: (min(manhattan(cells[k], p) for p in carriers), k))
