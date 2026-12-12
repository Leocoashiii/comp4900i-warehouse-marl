"""Carrier choice statistics (Report §4.4.4, §4.5): does a carrier choose the nearest requested shelf, dispatch
station or empty storage cell? Every carrier decision with >= 2 valid non-wait options (not a W-step check) is
classified; distance = Manhattan, ties count as nearest, `wait` is a miss. Draws no random numbers."""

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.agents.networks import CARRIER, IPPOPolicy
from src.agents.runner import run_episode
from src.agents.scripted import manhattan
from src.envs.actions import DELIVERED, NONE, REQUESTED
from src.envs.observations import MessageEnv
from src.envs.status import carrying_of

KINDS = ("request", "deliver", "return")
_KIND = {NONE: "request", REQUESTED: "deliver", DELIVERED: "return"}
TIMING = frozenset({"wall_time", "steps_per_sec"})


def classify_decision(env: MessageEnv, i: int, mask: np.ndarray, action: int) -> Optional[Dict]:
    """The choice record of agent i's decision `action` at the env's current step, or None if it is not counted
    (picker, W-step check, or fewer than 2 valid non-wait options)."""
    if i >= env.n_carriers or env.dec.ctl[i].w_check:
        return None
    wait = env.amap.wait(CARRIER)
    options = [int(k) for k in np.flatnonzero(mask) if k != wait]
    if len(options) < 2:
        return None
    cells = env.amap.index_to_rowcol[CARRIER]
    here = env.core.agent_rowcol(i)
    d = {k: manhattan(cells[k], here) for k in options}
    dmin = min(d.values())
    nearest = [k for k in options if d[k] == dmin]
    return dict(kind=_KIND[carrying_of(env.core, i)], agent=int(i), t=int(env.core.t), action=int(action),
                hit=int(action) in nearest, wait=int(action) == wait, n_options=len(options),
                n_nearest=len(nearest), chance=len(nearest) / len(options))


def run_with_choices(env: MessageEnv, act: Callable[[int, np.ndarray, np.ndarray], int],
                     seed: int) -> Tuple[Dict, List[Dict]]:
    """One episode through `run_episode` (same metrics); act(i, obs, mask) -> action. Returns (record, choices)."""
    choices: List[Dict] = []
    id_slice = env.layout["id"]

    def wrapped(o, m):
        i = int(np.argmax(o[id_slice]))
        a = int(act(i, o, m))
        rec = classify_decision(env, i, m, a)  # env is still at the decision step (run_episode steps after)
        if rec is not None:
            choices.append(rec | {"seed": int(seed)})
        return a

    res = run_episode(env, wrapped, int(seed))
    res["seed"] = int(seed)
    return res, choices


def evaluate_with_choices(env: MessageEnv, policy: IPPOPolicy, seeds: Sequence[int],
                          greedy: bool = False) -> Tuple[List[Dict], List[Dict]]:
    """`ippo.evaluate` plus the carrier choice records of every episode. Returns (episode records, choices)."""
    records, choices = [], []
    for s in seeds:
        gen = torch.Generator().manual_seed(int(s))
        res, ch = run_with_choices(env, lambda i, o, m, gen=gen: policy.act(i, o, m, gen, greedy=greedy)[0], s)
        records.append(res)
        choices.extend(ch)
    return records, choices


def scripted_with_choices(env: MessageEnv, act: Callable[[np.ndarray, np.ndarray], int],
                          seeds: Sequence[int]) -> Tuple[List[Dict], List[Dict]]:
    """Same for a scripted policy act(obs, mask) (reference: scripted-A hits 1.0)."""
    records, choices = [], []
    for s in seeds:
        res, ch = run_with_choices(env, lambda i, o, m: act(o, m), s)
        records.append(res)
        choices.extend(ch)
    return records, choices


def choice_summary(choices: List[Dict]) -> Dict[str, Dict]:
    """Per kind, pooled over all decisions: n, hit fraction, mean chance level, wait fraction."""
    out = {}
    for kind in KINDS:
        rs = [c for c in choices if c["kind"] == kind]
        if not rs:
            out[kind] = dict(n=0, hit=None, chance=None, wait=None)
            continue
        out[kind] = dict(n=len(rs), hit=float(np.mean([c["hit"] for c in rs])),
                         chance=float(np.mean([c["chance"] for c in rs])),
                         wait=float(np.mean([c["wait"] for c in rs])))
    return out


def records_match(stored: List[Dict], fresh: List[Dict], skip=TIMING) -> List:
    """Cell-by-cell comparison of episode records (every key of `stored` except `skip`); returns the differences.
    Keys only in `fresh` (e.g. the waiting fractions, absent from older records) are not compared."""
    diffs = []
    if len(stored) != len(fresh):
        diffs.append(("length", len(stored), len(fresh)))
    for n, (a, b) in enumerate(zip(stored, fresh)):
        for k in a:
            if k not in skip and (k not in b or a[k] != b[k]):
                diffs.append((n, k))
    return diffs
