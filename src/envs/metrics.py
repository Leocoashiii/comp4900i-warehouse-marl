"""Event log and episode metrics (Report §4.3-4.4): deliveries, coordination waiting, delivery cycles, shelf
return delay, return conflicts, clashes, stucks (EpisodeTracker, raw env state only, so it also serves the
heuristic) and wrapper events: decisions, duplicate task choices, claim releases, wasted travel (DecisionRecorder)."""

from collections import Counter
from typing import Dict, List, Optional

import numpy as np

from src.envs.actions import CARRIER, DELIVERED, NONE, REQUESTED
from src.envs.core import WarehouseCore
from src.envs.decisions import COMMITTED, DecisionEnv
from src.envs.status import PHASES, SERVICING, WAITING, carrying_of

# Definitions
#   Commitment start  the step count *before* the env step in which a carrier's env target became a storage
#                     cell while it held nothing (= the decision time). A later re-commitment replaces it.
#   L_deliver         delivery step - commitment start of the commitment that led to the load.
#   L_full            unload step - the same commitment start (the cycle including the return to storage).
#   Return delay      unload step - delivery step, per returned shelf. Shelves still out at T are counted as
#                     `unreturned_at_T` (censored, not in the mean).
#   Return conflict   a carrier holding a delivered shelf, busy towards storage cell X on the previous step,
#                     is freed by the env while still holding the shelf, and X now has a stored shelf
#                     (another carrier unloaded there first; env l. 385-387).
#   Waiting           agent-steps in phase `waiting`; per delivery = total / deliveries (None if 0).
#   Duplicates        denominator: new commitments of an empty carrier to a storage cell (a request; W-step
#                     "keep waiting" excluded); numerator: those whose cell any other carrier is already
#                     committed to, or claims, or also chooses on the same step (then both count).
#   Waiting fraction  per role: waiting agent-steps of that role / (number of agents of that role x steps).


def is_return_conflict(prev_carrying: str, carrying: str, prev_busy: bool, busy: bool,
                       prev_target_is_storage: bool, prev_target_now_occupied: bool) -> bool:
    """Return conflict, from one carrier's state on two consecutive steps."""
    return (prev_carrying == DELIVERED and carrying == DELIVERED and prev_busy and not busy
            and prev_target_is_storage and prev_target_now_occupied)


def _mean(xs):
    return float(np.mean(xs)) if xs else None


class EpisodeTracker:
    """Raw-state event log. Call reset() after the env reset, observe(info, phases) after every step."""

    def __init__(self, core: WarehouseCore):
        self.core = core
        self.n_c = core.config.n_carriers
        self._storage_ids = set(core.storage_ids)

    def reset(self) -> None:
        core = self.core
        self.t = 0
        self.deliveries = 0
        self.clashes = 0
        self.stucks = 0
        self.phase_steps = [Counter() for _ in range(core.n_agents)]
        self.cycles: List[Dict] = []  # one per loaded shelf
        self.return_conflicts = 0
        self.assignments = [0] * core.n_agents  # env-level target changes (heuristic "decisions")
        self._open: Dict[int, Dict] = {}  # shelf id -> cycle record while out of storage
        self._commit = [None] * self.n_c
        self._prev = [self._snapshot(i) for i in range(core.n_agents)]

    def _snapshot(self, i: int) -> Dict:
        a = self.core.agents[i]
        return dict(target=int(a.target), busy=bool(a.busy),
                    shelf=None if a.carrying_shelf is None else a.carrying_shelf.id,
                    carrying=carrying_of(self.core, i))

    def observe(self, info: Dict, phases: List[str]) -> None:
        core = self.core
        self.t += 1
        t = self.t
        self.deliveries += int(info["shelf_deliveries"])
        self.clashes += int(info["clashes"])
        self.stucks += int(info["stucks"])
        for i, p in enumerate(phases):
            self.phase_steps[i][p] += 1
        stored = core.stored_shelf_ids()
        for i in range(core.n_agents):
            prev, now = self._prev[i], self._snapshot(i)
            if now["target"] != prev["target"] and now["target"] != 0:
                self.assignments[i] += 1
            if i < self.n_c:
                self._carrier_events(i, prev, now, t, stored)
            self._prev[i] = now

    def _carrier_events(self, i, prev, now, t, stored) -> None:
        # commitment start: target newly a storage cell while empty-handed (decision time t - 1)
        if (now["shelf"] is None and now["target"] in self._storage_ids
                and now["target"] != prev["target"]):
            self._commit[i] = t - 1
        if prev["shelf"] is None and now["shelf"] is not None:  # load
            self._open[now["shelf"]] = dict(carrier=i, start=self._commit[i], load=t,
                                            deliver=None, unload=None)
            self._commit[i] = None
        if prev["carrying"] == REQUESTED and now["carrying"] == DELIVERED:  # delivery
            self._open[now["shelf"]]["deliver"] = t
        if prev["shelf"] is not None and now["shelf"] is None:  # unload into storage
            rec = self._open.pop(prev["shelf"])
            rec["unload"] = t
            self.cycles.append(rec)
        if prev["target"] in self._storage_ids:
            k = self.core.storage_ids.index(prev["target"])
            occupied = bool(stored[k] > 0)
        else:
            occupied = False
        if is_return_conflict(prev["carrying"], now["carrying"], prev["busy"], now["busy"],
                              prev["target"] in self._storage_ids, occupied):
            self.return_conflicts += 1

    def summary(self) -> Dict:
        recs = self.cycles + list(self._open.values())
        delivered = [r for r in recs if r["deliver"] is not None]
        l_deliver = [r["deliver"] - r["start"] for r in delivered if r["start"] is not None]
        returned = [r for r in self.cycles if r["deliver"] is not None]
        l_full = [r["unload"] - r["start"] for r in returned if r["start"] is not None]
        delays = [r["unload"] - r["deliver"] for r in returned]
        wait = [c[WAITING] for c in self.phase_steps]
        total_wait = int(sum(wait))
        n_c = self.n_c
        return dict(
            steps=self.t,
            deliveries=self.deliveries,
            deliveries_per_1000=1000.0 * self.deliveries / self.t if self.t else None,
            delivery_transitions=len(delivered),
            L_deliver=l_deliver, L_full=l_full, return_delay=delays,
            L_deliver_mean=_mean(l_deliver), L_full_mean=_mean(l_full), return_delay_mean=_mean(delays),
            unreturned_at_T=sum(1 for r in self._open.values() if r["deliver"] is not None),
            undelivered_at_T=sum(1 for r in self._open.values() if r["deliver"] is None),
            waiting_total=total_wait,
            waiting_carriers=int(sum(wait[:n_c])), waiting_picker=int(sum(wait[n_c:])),  # picker = all pickers
            waiting_fraction_carriers=sum(wait[:n_c]) / (n_c * self.t) if self.t else None,
            waiting_fraction_pickers=(sum(wait[n_c:]) / ((len(wait) - n_c) * self.t)
                                      if self.t and len(wait) > n_c else None),
            waiting_per_delivery=total_wait / self.deliveries if self.deliveries else None,
            servicing_steps=int(sum(c[SERVICING] for c in self.phase_steps)),
            phase_steps={p: [int(c[p]) for c in self.phase_steps] for p in PHASES},
            return_conflicts=self.return_conflicts,
            clashes=self.clashes, stucks=self.stucks,
            assignments=list(self.assignments),
        )


class DecisionRecorder:
    """Wrapper-only events. Call before_step(decisions) before env.step and after_step(info) after it."""

    def __init__(self, env: DecisionEnv):
        self.env = env

    def reset(self) -> None:
        n = self.env.n_agents
        self.decisions = [0] * n
        self.reasons = [Counter() for _ in range(n)]
        self.keep_waiting = [0] * n
        self.waits = [0] * n
        self.dup_num = 0
        self.dup_den = 0
        self.forced_exits = 0
        self.claims = 0
        self.claim_releases = 0
        self.wasted_travel = 0
        self.claims_abandoned = 0

    def before_step(self, decisions: Dict[int, int]) -> None:
        env = self.env
        new_request_choice = {}
        for i, k in decisions.items():
            c = env.ctl[i]
            self.decisions[i] += 1
            self.reasons[i][c.reason] += 1
            role = CARRIER if i < env.n_carriers else "picker"
            if c.w_check and k == c.target:
                self.keep_waiting[i] += 1
                continue
            if k == env.amap.wait(role):
                self.waits[i] += 1
                continue
            if (i < env.n_carriers and k < env.amap.n_storage
                    and env.core.agents[i].carrying_shelf is None):
                new_request_choice[i] = k
        for i, k in new_request_choice.items():
            self.dup_den += 1
            others = [j for j in range(env.n_carriers) if j != i]
            # committed (not deciding), keeping k at a W-step check, choosing k now, or claiming k
            dup = any((env.ctl[j].mode == COMMITTED and env.ctl[j].target == k)
                      or (env.ctl[j].w_check and env.ctl[j].target == k and decisions.get(j) == k)
                      or new_request_choice.get(j) == k or env.claims.get(k) == j for j in others)
            self.dup_num += int(dup)

    def after_step(self, info: Dict) -> None:
        self.forced_exits += len(info["forced_exits"])
        self.claims += len(info["claims"])
        self.claim_releases += len(info["claim_releases"])
        self.wasted_travel += sum(r["wasted_steps"] for r in info["claim_releases"])
        self.claims_abandoned += len(info["claims_abandoned"])

    def summary(self) -> Dict:
        return dict(
            decisions=list(self.decisions),
            decision_reasons=[dict(r) for r in self.reasons],
            keep_waiting=list(self.keep_waiting), waits=list(self.waits),
            duplicate_choices=self.dup_num, request_choices=self.dup_den,
            duplicate_fraction=self.dup_num / self.dup_den if self.dup_den else None,
            forced_exits=self.forced_exits, claims=self.claims, claim_releases=self.claim_releases,
            wasted_travel=self.wasted_travel, claims_abandoned=self.claims_abandoned,
        )
