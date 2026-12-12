"""IPPO with asynchronous decision-level (macro-action) transitions (Report §3.4): rollout, PPO update, validation,
checkpoints. Conditions A and B differ only in `messages`; `critic="state"` gives MAPPO (global-state critic) and
`critic="local_nomsg"` a critic that sees the observation without messages (Report §4.5)."""

import csv
import json
import os
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.agents.macro import EpisodeBuffer, episode_advantages
from src.agents.networks import CARRIER, DEFAULT_GAIN, PICKER, IPPOPolicy
from src.agents.ppo import RoleBatch, ppo_update
from src.agents.runner import run_episode
from src.envs.core import CoreConfig
from src.envs.observations import MessageEnv
from src.envs.state import build_state, state_layout

#     cfg = IPPOConfig(messages=False, run_seed=0, total_steps=1_000_000)
#     trainer = IPPOTrainer(cfg, out_dir="results/ippo/A_seed0")
#     trainer.train()
# One update = `episodes_per_update` whole episodes (T steps each). A "step" in the budget is one joint env step.
# Every agent decision is a sample (macro-action); continuation steps are not samples.
# RNG:
#   - network init: torch.manual_seed(run_seed) right before building the networks;
#   - training action sampling and minibatch shuffling: `self.train_gen` (seeded by run_seed), used for nothing else;
#   - evaluation: a fresh generator per episode, seeded by that episode's seed; it never touches train_gen;
#   - the env reseeds its global numpy RNG on every reset(seed), and episodes never interleave.
# So the evaluation schedule cannot change the training trajectory.

# local = IPPO (critic sees the agent's obs), state = MAPPO (global state);
# local_nomsg = IPPO whose critic sees the agent's obs with every message slot missing (= A's critic input)
CRITICS = ("local", "state", "local_nomsg")

VALIDATION_SEEDS = tuple(range(10000, 10020))
TEST_SEEDS = tuple(range(20000, 20100))
EPISODES_PER_RUN_SEED = 10_000  # training episode seeds 100000 + run_seed * 10000 + index
MAX_EPISODES_PER_RUN = 60_000  # hard cap 3*10^7 steps, extended seeds beyond the first 10,000 episodes


def training_episode_seed(run_seed: int, episode_index: int) -> int:
    """100000 + run_seed * 10000 + index for the first 10,000 episodes; 1,000,000 * (run_seed + 1) + index after that."""
    if not 0 <= episode_index < MAX_EPISODES_PER_RUN:
        raise ValueError(f"episode index {episode_index} outside the run's seed range")
    if episode_index < EPISODES_PER_RUN_SEED:
        return 100_000 + run_seed * EPISODES_PER_RUN_SEED + episode_index
    return 1_000_000 * (run_seed + 1) + episode_index


@dataclass
class IPPOConfig:
    messages: bool = False  # False = condition A, True = condition B
    run_seed: int = 0
    total_steps: int = 1_000_000
    # environment
    horizon: int = 500
    wait_steps: int = 8
    n_requests: int = 2
    # learning
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 3e-4
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: Sequence[int] = (128, 128)
    actor_out_gain: float = DEFAULT_GAIN  # orthogonal gain of the actor output layer (book: sqrt(2))
    episodes_per_update: int = 10
    critic: str = "local"  # "local" = IPPO, "state" = MAPPO, "local_nomsg" = E1 (training only)
    # evaluation
    eval_interval: int = 100_000
    eval_seeds: Sequence[int] = field(default=VALIDATION_SEEDS)
    eval_greedy: bool = True  # also record the greedy column
    save_checkpoints: bool = True
    # Long training: after `late_eval_from` steps validate every `late_eval_interval` steps (0 = off, the old schedule)
    late_eval_interval: int = 0
    late_eval_from: int = 2_000_000
    # None = a checkpoint at every validation point (as before); else only at these steps
    checkpoint_steps: Optional[Sequence[int]] = None

    def __post_init__(self):
        if self.critic not in CRITICS:
            raise ValueError(f"critic must be one of {CRITICS}, got {self.critic!r}")
        steps_per_update = self.horizon * self.episodes_per_update
        if self.total_steps % steps_per_update:
            raise ValueError("total_steps must be a multiple of horizon * episodes_per_update")
        if self.eval_interval and self.eval_interval % steps_per_update:
            raise ValueError("eval_interval must be a multiple of horizon * episodes_per_update")
        if self.late_eval_interval and self.late_eval_interval % steps_per_update:
            raise ValueError("late_eval_interval must be a multiple of horizon * episodes_per_update")
        if self.checkpoint_steps is not None and any(s % steps_per_update for s in self.checkpoint_steps):
            raise ValueError("checkpoint_steps must be multiples of horizon * episodes_per_update")
        if self.total_steps // self.horizon > MAX_EPISODES_PER_RUN:
            raise ValueError("budget exceeds the run's episode seeds (hard cap)")

    @property
    def condition(self) -> str:
        return "B" if self.messages else "A"

    @property
    def algo(self) -> str:
        return "MAPPO" if self.critic == "state" else "IPPO"

    def eval_due(self, steps: int) -> bool:
        """Validation schedule: every eval_interval steps: every late_eval_interval after late_eval_from."""
        if not self.eval_interval:
            return False
        if self.late_eval_interval and steps > self.late_eval_from:
            return steps % self.late_eval_interval == 0
        return steps % self.eval_interval == 0

    def core_config(self) -> CoreConfig:
        return CoreConfig(n_requests=self.n_requests, horizon=self.horizon)


def make_env(cfg: IPPOConfig) -> MessageEnv:
    return MessageEnv(messages=cfg.messages, config=cfg.core_config(), wait_steps=cfg.wait_steps)


def build_policy(cfg: IPPOConfig, env: MessageEnv) -> IPPOPolicy:
    torch.manual_seed(cfg.run_seed)
    n_actions = {CARRIER: env.amap.n_actions(CARRIER), PICKER: env.amap.n_actions(PICKER)}
    return IPPOPolicy(env.obs_size, n_actions, env.n_carriers, cfg.hidden, cfg.actor_out_gain)


def make_critic_input(cfg: IPPOConfig, env: MessageEnv) -> Optional[Callable[[int], np.ndarray]]:
    """None for IPPO (the critic sees the agent's obs); for MAPPO, i -> global state of agent i now."""
    if cfg.critic == "local":
        return None
    if cfg.critic == "local_nomsg":  # E1: own obs with every message slot missing (A's critic input)
        return env.obs_without_messages
    layout = state_layout(env)
    if layout.size != env.obs_size:  # the role critics are built with obs_size inputs (same sizes as IPPO)
        raise ValueError(f"state size {layout.size} != observation size {env.obs_size}")
    return lambda i: build_state(env, i, layout)


def collect_episode(env: MessageEnv, policy: IPPOPolicy, seed: int, gamma: float,
                    generator: torch.Generator,
                    critic_input: Optional[Callable[[int], np.ndarray]] = None) -> EpisodeBuffer:
    """One training episode with stochastic actions; returns the closed macro transitions.
    `critic_input` (MAPPO): the critic's input for agent i at the current step; None = IPPO."""
    buf = EpisodeBuffer(env.n_agents, gamma)
    obs, need = env.reset(seed)
    t = 0
    while True:
        decisions = {}
        for i in need:
            mask = env.mask(i)
            a, logp, v = policy.act(i, obs[i], mask, generator)
            cin = None
            if critic_input is not None:  # V(s_t, i) at the decision point (act's V(o) is discarded)
                cin = critic_input(i)
                v = policy.value(i, cin)
            buf.decide(i, t, obs[i], mask, a, logp, v, critic_obs=cin)
            decisions[i] = a
        obs, reward, truncated, info, need = env.step(decisions)
        buf.add_reward(t, reward)
        t += 1
        assert env.core.t == t
        if truncated:
            if critic_input is None:
                values_T = {i: policy.value(i, obs[i]) for i in range(env.n_agents)}
            else:
                values_T = {i: policy.value(i, critic_input(i)) for i in range(env.n_agents)}  # bootstrap at T with V(s_T, i)
            buf.truncate(t, values_T)
            return buf


def evaluate(env: MessageEnv, policy: IPPOPolicy, seeds: Sequence[int], greedy: bool) -> List[Dict]:
    """each episode samples with a generator seeded by its own episode seed (or argmax)."""
    out = []
    for s in seeds:
        gen = torch.Generator().manual_seed(int(s))
        # run_episode passes only (obs, mask); the agent index is in the obs id one-hot
        id_slice = env.layout["id"]

        def act(o, m, gen=gen):
            i = int(np.argmax(o[id_slice]))
            return policy.act(i, o, m, gen, greedy=greedy)[0]

        res = run_episode(env, act, int(s))
        res["seed"] = int(s)
        out.append(res)
    return out


EVAL_KEYS = ("duplicate_fraction", "claim_releases", "wasted_travel", "waiting_per_delivery", "clashes",
             "return_conflicts", "return_delay_mean", "unreturned_at_T")  # last two: shelf-return check


def summarize_eval(res: List[Dict], prefix: str) -> Dict:
    """Mean ± sample SD of deliveries and the means of EVAL_KEYS over evaluation episodes."""
    d = np.array([r["deliveries"] for r in res], dtype=float)
    row = {f"{prefix}/deliveries_mean": float(d.mean()),
           f"{prefix}/deliveries_sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0}
    for key in EVAL_KEYS:
        vals = [r[key] for r in res if r.get(key) is not None]
        row[f"{prefix}/{key}"] = float(np.mean(vals)) if vals else None
    return row


class IPPOTrainer:
    def __init__(self, cfg: IPPOConfig, out_dir: Optional[str] = None):
        torch.set_num_threads(1)
        self.cfg = cfg
        self.env = make_env(cfg)
        self.eval_env = make_env(cfg)
        # condition B is also evaluated with its messages masked (every slot missing, zero payload)
        self.nomsg_env = make_env(replace(cfg, messages=False)) if cfg.messages else None
        self.policy = build_policy(cfg, self.env)
        self.critic_input = make_critic_input(cfg, self.env)  # None = IPPO
        self.optimizers = {role: torch.optim.Adam(net.parameters(), lr=cfg.lr)
                           for role, net in self.policy.nets.items()}
        self.train_gen = torch.Generator().manual_seed(cfg.run_seed)
        self.steps = 0
        self.episodes = 0
        self.out_dir = out_dir
        self.train_log: List[Dict] = []
        self.eval_log: List[Dict] = []
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "config.json"), "w") as f:
                json.dump(asdict(self.cfg) | {"condition": cfg.condition, "algo": cfg.algo}, f, indent=2,
                          default=list)

    # ------------------------------------------------------------- rollout + update
    def collect(self) -> List[EpisodeBuffer]:
        bufs = []
        for _ in range(self.cfg.episodes_per_update):
            seed = training_episode_seed(self.cfg.run_seed, self.episodes)
            bufs.append(collect_episode(self.env, self.policy, seed, self.cfg.gamma, self.train_gen,
                                        self.critic_input))
            self.episodes += 1
            self.steps += self.cfg.horizon
        return bufs

    def role_batches(self, bufs: List[EpisodeBuffer]) -> Dict[str, RoleBatch]:
        rows = {role: [] for role in self.policy.nets}
        for buf in bufs:
            for i, (adv, ret) in enumerate(episode_advantages(buf, self.cfg.gamma, self.cfg.gae_lambda)):
                role = self.policy.role(i)
                rows[role].extend((tr, a, r) for tr, a, r in zip(buf.traj[i], adv, ret))
        out = {}
        for role, rs in rows.items():
            out[role] = RoleBatch(
                obs=torch.as_tensor(np.stack([tr.obs for tr, _, _ in rs]), dtype=torch.float32),
                mask=torch.as_tensor(np.stack([tr.mask for tr, _, _ in rs]), dtype=torch.bool),
                action=torch.as_tensor([tr.action for tr, _, _ in rs], dtype=torch.long),
                logp=torch.as_tensor([tr.logp for tr, _, _ in rs], dtype=torch.float32),
                adv=torch.as_tensor([a for _, a, _ in rs], dtype=torch.float32),
                ret=torch.as_tensor([r for _, _, r in rs], dtype=torch.float32),
                critic_obs=(None if self.critic_input is None else  # MAPPO critic input
                            torch.as_tensor(np.stack([tr.critic_obs for tr, _, _ in rs]), dtype=torch.float32)))
        return out

    def update(self, bufs: List[EpisodeBuffer]) -> Dict:
        c = self.cfg
        stats = {}
        for role, batch in self.role_batches(bufs).items():
            m = ppo_update(self.policy.nets[role], self.optimizers[role], batch, epochs=c.epochs,
                           minibatches=c.minibatches, clip=c.clip, entropy_coef=c.entropy_coef,
                           value_coef=c.value_coef, max_grad_norm=c.max_grad_norm,
                           generator=self.train_gen)
            stats.update({f"{role}/{k}": v for k, v in m.items()})
        return stats

    # ------------------------------------------------------------- evaluation
    def run_eval(self) -> Dict:
        c = self.cfg
        row = {"steps": self.steps, "episodes": self.episodes}
        modes = [("sample", self.eval_env, False)]
        if c.eval_greedy:
            modes.append(("greedy", self.eval_env, True))
        if self.nomsg_env is not None:  # B only, stochastic, messages masked
            modes.append(("sample_nomsg", self.nomsg_env, False))
        for name, env, greedy in modes:
            res = evaluate(env, self.policy, c.eval_seeds, greedy)
            row.update(summarize_eval(res, prefix=name))
            if self.out_dir:
                with open(os.path.join(self.out_dir, "eval_episodes.jsonl"), "a") as f:
                    for r in res:
                        f.write(json.dumps({"steps": self.steps, "mode": name, **_jsonable(r)}) + "\n")
        self.eval_log.append(row)
        if self.out_dir:
            _append_csv(os.path.join(self.out_dir, "eval.csv"), row)
            if c.save_checkpoints and c.checkpoint_steps is None:
                self.save(self._checkpoint_path())
        return row

    # ------------------------------------------------------------- main loop
    def train(self, log_every: int = 1, verbose: bool = True) -> None:
        c = self.cfg
        if c.eval_interval:
            self._print(self.run_eval(), verbose)
        while self.steps < c.total_steps:
            t0 = time.perf_counter()
            bufs = self.collect()
            t1 = time.perf_counter()
            stats = self.update(bufs)
            t2 = time.perf_counter()
            row = {"steps": self.steps, "episodes": self.episodes,
                   "train/deliveries_mean": float(np.mean([_raw_total(b) for b in bufs])),
                   "time/collect": t1 - t0, "time/update": t2 - t1,
                   "time/steps_per_sec": c.horizon * c.episodes_per_update / (t2 - t0)}
            row.update(_choice_stats(bufs, self.env, self.policy))
            row.update(stats)
            self.train_log.append(row)
            if self.out_dir:
                _append_csv(os.path.join(self.out_dir, "train.csv"), row)
            if verbose and (len(self.train_log) % log_every == 0):
                print(f"[{self._tag()}] steps {self.steps:>8d}  train deliveries "
                      f"{row['train/deliveries_mean']:5.2f}  ent c/p {row.get('carrier/entropy', 0):.2f}/"
                      f"{row.get('picker/entropy', 0):.2f}  {row['time/steps_per_sec']:.0f} steps/s", flush=True)
            if c.eval_due(self.steps):
                self._print(self.run_eval(), verbose)
            if self.out_dir and c.save_checkpoints and c.checkpoint_steps is not None \
                    and self.steps in c.checkpoint_steps:  # checkpoints only at the listed steps
                self.save(self._checkpoint_path())
        if self.out_dir:
            self.save(os.path.join(self.out_dir, "final.pt"))

    def _checkpoint_path(self) -> str:
        return os.path.join(self.out_dir, "checkpoints", f"step_{self.steps:08d}.pt")

    def _tag(self) -> str:
        c = self.cfg
        if c.critic == "local":
            return f"{c.condition} s{c.run_seed}"
        label = "E1" if c.critic == "local_nomsg" else c.algo
        return f"{label}-{c.condition} s{c.run_seed}"

    def _print(self, row: Dict, verbose: bool) -> None:
        if verbose:
            g = f"  greedy {row['greedy/deliveries_mean']:.2f}" if "greedy/deliveries_mean" in row else ""
            if "sample_nomsg/deliveries_mean" in row:
                g += f"  no-msg {row['sample_nomsg/deliveries_mean']:.2f}"
            print(f"[{self._tag()}] EVAL steps {row['steps']:>8d}  sample "
                  f"{row['sample/deliveries_mean']:.2f} ± {row['sample/deliveries_sd']:.2f}{g}", flush=True)

    # ------------------------------------------------------------- checkpoints
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"config": asdict(self.cfg), "steps": self.steps, "episodes": self.episodes,
                    "policy": self.policy.state_dict(),
                    "optimizers": {k: o.state_dict() for k, o in self.optimizers.items()},
                    "train_gen": self.train_gen.get_state()}, path)


def load_policy(path: str) -> Tuple[IPPOPolicy, IPPOConfig]:
    ck = torch.load(path, weights_only=False)
    cfg = IPPOConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in ck["config"].items()})
    policy = build_policy(cfg, make_env(cfg))
    policy.load_state_dict(ck["policy"])
    return policy, cfg


# ----------------------------------------------------------------------------- helpers
def _raw_total(buf: EpisodeBuffer) -> float:
    """Episode deliveries = undiscounted reward of any one agent's transitions (all share r_t)."""
    return float(sum(tr.reward_raw for tr in buf.traj[0]))


def _choice_stats(bufs: List[EpisodeBuffer], env: MessageEnv, policy: IPPOPolicy) -> Dict:
    out = {}
    for role in policy.nets:
        trs = [tr for b in bufs for i, traj in enumerate(b.traj) if policy.role(i) == role for tr in traj]
        wait = env.amap.wait(role)
        out[f"{role}/decisions_per_ep"] = len(trs) / len(bufs)
        out[f"{role}/wait_frac"] = float(np.mean([tr.action == wait for tr in trs])) if trs else 0.0
        out[f"{role}/mean_tau"] = float(np.mean([tr.tau for tr in trs])) if trs else 0.0
    return out


def _jsonable(d: Dict) -> Dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, (np.floating,)):
            v = float(v)
        try:
            json.dumps(v)
        except TypeError:
            v = str(v)
        out[k] = v
    return out


def _append_csv(path: str, row: Dict) -> None:
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:  # columns fixed by the first row
        if new:
            fields = list(row)
        else:
            with open(path) as g:
                fields = next(csv.reader(g))
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", restval="")
        if new:
            w.writeheader()
        w.writerow(row)
