"""Train one IPPO run (Report §3.4; main runs §4.3): python scripts/train_ippo.py --condition A --run-seed 0 --steps 2000000.
--critic state trains MAPPO, --critic local_nomsg the critic-without-messages variant E1 (§4.5); --late-eval-interval,
--late-eval-from and --checkpoint-steps set the long-training schedule (§4.6). Writes config.json, train.csv, eval.csv,
eval_episodes.jsonl, checkpoints/ and final.pt to --out (default results/<learner>/...); never overwrites a folder."""

import argparse
import os
import sys
from typing import Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.ippo import IPPOConfig, IPPOTrainer  # noqa: E402

# flag name -> IPPOConfig field; None on the command line means "keep the IPPOConfig default"
TUNING_FLAGS = {"lr": "lr", "actor_out_gain": "actor_out_gain", "episodes_per_update": "episodes_per_update"}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--condition", choices=["A", "B"], required=True)
    p.add_argument("--run-seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--eval-interval", type=int, default=100_000)
    p.add_argument("--out", default=None)
    p.add_argument("--lr", type=float, default=None, help="Adam learning rate (default 3e-4)")
    p.add_argument("--actor-out-gain", type=float, default=None,
                   help="orthogonal init gain of the actor output layer only (default: sqrt(2), book)")
    p.add_argument("--episodes-per-update", type=int, default=None,
                   help="whole episodes per PPO update (default 10)")
    p.add_argument("--critic", choices=["local", "state", "local_nomsg"], default="local",
                   help="critic input: local = IPPO (default), state = MAPPO global state, "
                        "local_nomsg = obs without messages (E1)")
    p.add_argument("--late-eval-interval", type=int, default=0,
                   help="long training: validation interval after --late-eval-from (default 0 = off)")
    p.add_argument("--late-eval-from", type=int, default=2_000_000)
    p.add_argument("--checkpoint-steps", type=int, nargs="+", default=None,
                   help="long training: save checkpoints only at these steps (default: at every validation point)")
    return p.parse_args(argv)


def build_config(args: argparse.Namespace) -> IPPOConfig:
    overrides = {field: getattr(args, flag) for flag, field in TUNING_FLAGS.items()
                 if getattr(args, flag) is not None}
    if args.late_eval_interval:
        overrides.update(late_eval_interval=args.late_eval_interval, late_eval_from=args.late_eval_from)
    if args.checkpoint_steps is not None:
        overrides["checkpoint_steps"] = tuple(args.checkpoint_steps)
    return IPPOConfig(messages=args.condition == "B", run_seed=args.run_seed, total_steps=args.steps,
                      eval_interval=args.eval_interval, critic=args.critic, **overrides)


def default_out(args: argparse.Namespace) -> str:
    folder = {"state": "mappo", "local_nomsg": "e1"}.get(args.critic, "ippo")
    return os.path.join("results", folder, f"{args.condition}_seed{args.run_seed}_{args.steps}")


def main(argv: Optional[Sequence[str]] = None):
    args = parse_args(argv)
    cfg = build_config(args)
    out = args.out or default_out(args)
    if os.path.exists(out):
        sys.exit(f"{out} already exists; choose another --out or move it away")
    IPPOTrainer(cfg, out_dir=out).train()
    print(f"done: {out}")


if __name__ == "__main__":
    main()
