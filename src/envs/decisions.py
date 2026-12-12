"""Decision layer (Report §3.1-3.2): decision points, `wait`, the periodic "keep waiting" check every W steps,
the forced exit, and the claim rule for two carriers committed to the same requested shelf."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from src.envs.actions import CARRIER, ActionMap, agent_mask, forced_exit, role_of
from src.envs.core import CoreConfig, WarehouseCore
from src.envs.status import PhaseTracker, is_waiting

# Decision points: reset; the env sets busy=False on a committed agent (load, unload, delivery, stuck
# release, picker timeout, occupied return cell); a wait ends (early on the step after the public request
# flags change); the wrapper releases an agent (claim rule); every W steps while waiting at a service cell.
# At the W-step check, choosing the current target again does nothing to the env (its index is unmasked
# for this check only); any other answer releases the agent first, then sends the new target.
# A carrier with no valid action is sent to the nearest parking cell; on arrival it is released (by the env
# if empty, by this wrapper if it holds a shelf). Every non-wait decision must make the agent busy.
# Claim rule: an empty, busy carrier committed to requested shelf X and standing on X claims X (standing on
# X without that commitment is not a claim; ties: lower agent index). Every other carrier committed to X is
# released at once and its steps since committing are wasted travel; committing to an already claimed shelf
# is not sent to the env and releases on that step. A carrier that lost the claim on X masks X until X's
# request flag disappears.
#
# Usage (step level; continuation steps are not decisions and need no input):
#     env = DecisionEnv()
#     need = env.reset(seed)                    # agents that must decide now
#     while True:
#         decisions = {i: policy(i, env.mask(i)) for i in need}
#         reward, truncated, info, need = env.step(decisions)
#         if truncated: break
# Agents not deciding get env action 0, which the env ignores for busy agents and treats as "stay" for idle
# (waiting) agents.

# Agent modes in the wrapper
DECIDE = "decide"  # must choose an action before the next step
COMMITTED = "committed"  # has a target (travelling, being serviced or waiting for the partner)
WAIT = "wait"  # chose `wait`; idle for up to W steps
FORCED_EXIT = "forced_exit"  # driving to the nearest parking cell, no decision

# Reasons for a decision point (reported in info["decisions"])
R_RESET = "reset"
R_ENV_FREE = "env_free"  # env set busy=False (service done, stuck release, picker timeout, ...)
R_WAIT_END = "wait_end"
R_REQUESTS_CHANGED = "requests_changed"
R_W_CHECK = "w_check"  # periodic re-decision while waiting for the partner
R_FORCED_EXIT_DONE = "forced_exit_done"
R_CLAIM_LOST = "claim_lost"


@dataclass
class AgentControl:
    mode: str = DECIDE
    reason: Optional[str] = None  # why the current decision is needed
    target: Optional[int] = None  # our action index of the committed target
    committed_at: int = 0  # env step count when the current target was chosen
    w_check: bool = False  # the pending decision is a W-step check
    wait_left: int = 0  # steps left in a `wait`
    service_wait: int = 0  # consecutive steps waiting for the partner at a service cell
    exit_cell: Optional[Tuple[int, int]] = None  # forced-exit target cell
    lost: Set[int] = field(default_factory=set)  # storage indices whose claim was lost


class DecisionEnv:
    def __init__(self, config: CoreConfig = CoreConfig(), wait_steps: int = 8):
        if wait_steps < 1:
            raise ValueError("wait_steps (W) must be >= 1")
        self.core = WarehouseCore(config)
        self.amap = ActionMap(self.core)
        self.W = wait_steps
        self.n_agents = self.core.n_agents
        self.n_carriers = config.n_carriers
        self.ctl: List[AgentControl] = []
        self.claims: Dict[int, int] = {}  # storage index -> claiming carrier
        self._prev_flags: Optional[np.ndarray] = None
        self._truncated = True
        self.status = PhaseTracker(self.core)  # phases after every step
        # each agent's committed target (our action index, None = no task) after the decisions of
        # the last step, taken just before the env advanced. The message layer reads it.
        self.sent_targets: List[Optional[int]] = []
        self._reset_step_log()

    # ------------------------------------------------------------------ API
    def reset(self, seed: int) -> List[int]:
        self.core.reset(seed)
        self.ctl = [AgentControl() for _ in range(self.n_agents)]
        self.claims = {}
        self._prev_flags = self.core.request_flags()
        self._reset_step_log()
        self._truncated = False
        self.sent_targets = [None] * self.n_agents
        for i in range(self.n_agents):
            self._mark_decision(i, R_RESET)
        self.status.reset()
        return self.need_decision()

    @property
    def phases(self) -> List[str]:
        """Every agent's phase in the current state."""
        return self.status.phases

    def need_decision(self) -> List[int]:
        if self._truncated:
            return []
        return [i for i, c in enumerate(self.ctl) if c.mode == DECIDE]

    def mask(self, i: int) -> np.ndarray:
        """Valid actions for agent i, which must be waiting for a decision."""
        c = self.ctl[i]
        if c.mode != DECIDE:
            raise ValueError(f"agent {i} does not need a decision (mode {c.mode})")
        mask = self._mask_result(i).mask.copy()
        if c.w_check:
            mask[c.target] = True  # "keep waiting" is selectable at the W-step check
        assert mask.any(), f"all-zero mask for agent {i}"
        return mask

    def cancel(self, i: int, reason: str) -> None:
        """Release agent i from its current task; it must decide before the next step (tests, tools)."""
        if self._truncated:
            raise RuntimeError("episode is over")
        self.core.release(i)
        self._mark_decision(i, reason)

    def step(self, decisions: Dict[int, int]):
        """Apply one decision per deciding agent, advance one env step.

        Returns (team_reward, truncated, info, need) where `need` lists the agents that must
        decide before the next step. info adds:
          decisions:       {agent: reason} for every agent in `need`
          forced_exits:    agents sent to a parking cell this step
          claims:          [(carrier, storage index)] claims made this step
          claim_releases:  [{"agent", "index", "wasted_steps"}] losers released this step
          claims_abandoned:[(carrier, storage index)] claims dropped because the claimant left
        """
        if self._truncated:
            raise RuntimeError("step() called on a finished episode; call reset(seed) first")
        need = self.need_decision()
        if sorted(decisions) != need:
            raise ValueError(f"decisions given for {sorted(decisions)}, needed for {need}")

        t0 = self.core.t
        env_actions = [0] * self.n_agents
        sent: Dict[int, int] = {}
        for i, k in decisions.items():
            k = int(k)
            if not self.mask(i)[k]:
                raise ValueError(f"agent {i}: action {k} is masked")
            c, role = self.ctl[i], role_of(self.core, i)
            if c.w_check:
                c.w_check = False
                if k == c.target:  # keep waiting, env untouched
                    c.mode, c.reason, c.service_wait = COMMITTED, None, 0
                    continue
                self.core.release(i)  # a different answer releases the agent first
            c.reason = None
            if k == self.amap.wait(role):
                c.mode, c.target, c.wait_left = WAIT, None, self.W
                continue
            c.mode, c.target, c.service_wait, c.committed_at = COMMITTED, k, 0, t0
            if role == CARRIER and self.claims.get(k, i) != i:
                continue  # shelf already claimed by another carrier; released after this step
            env_actions[i] = sent[i] = self.amap.to_env(role, k)

        self.sent_targets = [c.target if c.mode == COMMITTED else None for c in self.ctl]
        self._reset_step_log()
        reward, _terminated, truncated, info = self.core.step(env_actions)

        for i, env_id in sent.items():  # every non-wait decision makes the agent busy
            a = self.core.agents[i]
            assert a.busy and a.target == env_id, f"agent {i}: target {env_id} did not start a task"

        flags = self.core.request_flags()
        requests_changed = not np.array_equal(flags, self._prev_flags)
        self._prev_flags = flags
        self._truncated = truncated
        if not truncated:
            self._apply_claim_rule(flags)
            self._update_decision_points(requests_changed)
            self._check_invariants()
        self.status.update()  # after the wrapper's releases and forced exits

        info = dict(info)
        info.update(self._step_log)
        info["phases"] = list(self.status.phases)
        info["serviced"] = list(self.status.serviced)
        return reward, truncated, info, self.need_decision()

    # ------------------------------------------------------------- internals
    def _reset_step_log(self) -> None:
        self._step_log = {"decisions": {}, "forced_exits": [], "claims": [],
                          "claim_releases": [], "claims_abandoned": []}

    def _mask_result(self, i: int):
        return agent_mask(self.core, self.amap, i, lost=self.ctl[i].lost)

    def _mark_decision(self, i: int, reason: str, w_check: bool = False) -> None:
        c = self.ctl[i]
        c.mode, c.reason, c.w_check = DECIDE, reason, w_check
        c.service_wait, c.wait_left = 0, 0
        if w_check:
            self._step_log["decisions"][i] = reason
            return
        c.target, c.exit_cell = None, None
        if self._mask_result(i).forced_exit:  # no choice, not a decision
            c.mode, c.reason = FORCED_EXIT, None
            c.exit_cell = forced_exit(self.core, i)
            self._step_log["forced_exits"].append(i)
            return
        self._step_log["decisions"][i] = reason

    def _apply_claim_rule(self, flags: np.ndarray) -> None:
        """Claim rule, run after every env step (before the other decision points)."""
        # A claim, and a lost-claim memory, end when the shelf is no longer a stored request
        # (lifted by the claimant, or delivered).
        for k in [k for k in self.claims if not flags[k]]:
            del self.claims[k]
        for c in self.ctl:
            c.lost = {k for k in c.lost if flags[k]}
        # A claimant that left its shelf (W-step check with a new answer) gives up the claim.
        for k, j in list(self.claims.items()):
            if self.ctl[j].target != k:
                del self.claims[k]
                self._step_log["claims_abandoned"].append((j, k))
        # New claims: committed, busy, empty-handed, standing on the shelf. Lower index first.
        cells = self.amap.index_to_rowcol[CARRIER]
        for i in range(self.n_carriers):
            c, a = self.ctl[i], self.core.agents[i]
            k = c.target
            if (c.mode == COMMITTED and k is not None and k < self.amap.n_storage and flags[k]
                    and k not in self.claims and a.busy and a.carrying_shelf is None
                    and self.core.agent_rowcol(i) == cells[k]):
                self.claims[k] = i
                self._step_log["claims"].append((i, k))
        # Release every other carrier committed to a claimed shelf (also commitments to an already claimed shelf).
        for k, j in self.claims.items():
            for i in range(self.n_carriers):
                c = self.ctl[i]
                if i != j and c.mode == COMMITTED and c.target == k:
                    self._step_log["claim_releases"].append(
                        {"agent": i, "index": k, "wasted_steps": self.core.t - c.committed_at})
                    self.core.release(i)
                    c.lost.add(k)
                    self._mark_decision(i, R_CLAIM_LOST)

    def _waiting_for_partner(self, i: int) -> bool:
        """Coordination 'waiting' for a committed agent (shared definition in src/envs/status.py)."""
        return is_waiting(self.core, i)

    def _update_decision_points(self, requests_changed: bool) -> None:
        just_marked = set(self._step_log["decisions"]) | set(self._step_log["forced_exits"])
        for i, c in enumerate(self.ctl):
            if i in just_marked:
                continue  # already handled by the claim rule this step
            a = self.core.agents[i]
            if c.mode == COMMITTED:
                if not a.busy:
                    self._mark_decision(i, R_ENV_FREE)
                elif self._waiting_for_partner(i):
                    c.service_wait += 1
                    if c.service_wait >= self.W:
                        self._mark_decision(i, R_W_CHECK, w_check=True)
                else:
                    c.service_wait = 0
            elif c.mode == WAIT:
                c.wait_left -= 1
                if requests_changed:
                    self._mark_decision(i, R_REQUESTS_CHANGED)
                elif c.wait_left <= 0:
                    self._mark_decision(i, R_WAIT_END)
            elif c.mode == FORCED_EXIT:
                if not a.busy:  # empty carrier: the env frees it on arrival
                    self._mark_decision(i, R_FORCED_EXIT_DONE)
                elif a.path == [] and self.core.agent_rowcol(i) == c.exit_cell:
                    self.core.release(i)  # holding a shelf: the env never frees it
                    self._mark_decision(i, R_FORCED_EXIT_DONE)
            else:
                raise AssertionError(f"agent {i} still in mode {c.mode} after a step")

    def _check_invariants(self) -> None:
        for i, c in enumerate(self.ctl):
            # An idle agent must be deciding or in a wait; anything else would be stuck forever.
            if not self.core.agents[i].busy:
                assert c.mode in (DECIDE, WAIT), f"agent {i} idle in mode {c.mode}"
        for k, j in self.claims.items():
            # After the claim rule, nobody but the claimant is committed to a claimed shelf.
            others = [i for i in range(self.n_carriers)
                      if i != j and self.ctl[i].mode == COMMITTED and self.ctl[i].target == k]
            assert not others, f"carriers {others} still committed to shelf {k} claimed by {j}"
