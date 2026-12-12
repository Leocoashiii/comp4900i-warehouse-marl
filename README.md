# Measuring How Fixed-Protocol Intent Sharing Affects Coordination and Learning Stability in a Simulated Warehouse

Code for the COMP 4900I report: two carriers and one picker in the TA-RWARE `tiny` warehouse learn with IPPO
(decision-level PPO) with or without a fixed-format broadcast message (committed target, carrying flag, phase). The
messages are shared state information with a fixed format; they are not learned communication.

## Dependencies and installation

Tested on macOS (Apple M1 Pro) with Python 3.10.22; the same steps work on Linux. Two third-party repositories are used:

| repository | commit | use |
|---|---|---|
| [TA-RWARE](https://github.com/uoe-agents/task-assignment-robotic-warehouse) | `6109c33f7228cace1e463c81f0568b754ff5f198` | the environment (installed, not edited) |
| [MARL book codebase](https://github.com/marl-book/codebase) | `23a5ed238ac2e29131f84c36b2ce9098945211db` | source of the network and PPO-loss code adapted in `src/agents/networks.py` and `src/agents/ppo.py` (see their file headers); not needed at run time |

From the repository root:

```bash
conda create -n warehouse python=3.10 -y
conda activate warehouse
pip install -r requirements.txt
git clone https://github.com/uoe-agents/task-assignment-robotic-warehouse.git external/task-assignment-robotic-warehouse
git -C external/task-assignment-robotic-warehouse checkout 6109c33f7228cace1e463c81f0568b754ff5f198
pip install --no-build-isolation "pyastar2d @ git+https://github.com/raulsteleac/pyastar2d_TARWARE@ff9257df2166e659f6c0a51bfc09b119db58d3d8"
pip install --no-build-isolation -e external/task-assignment-robotic-warehouse
```

`pyastar2d` (a C++ extension, needs a C/C++ compiler: Xcode command line tools on macOS, `build-essential` on Linux)
fails to build under pip's build isolation, hence `--no-build-isolation`. On Windows, use WSL2 with the Linux steps.
All commands below are run from the repository root with this environment active.

## Run the tests

```bash
python -m pytest -q
```

Tests that need the raw `results/` folder are skipped.

## Verify the archived results and redraw Figures 2 and 4

```
(cd report/data && sha256sum -c SHA256SUMS)   # macOS: shasum -a 256 -c SHA256SUMS
python scripts/plot_report_figures.py --only 2 4 --out /tmp/warehouse-figs
```

The script reads `report/data/`, cross-checks every plotted number against the stored summary tables (it stops on
any difference) and writes the PDF/PNG and the plotted numbers as CSV. `report/data/README.md` says which file holds
which result.

| report figure | file | redraw |
|---|---|---|
| Figure 1 (layout) | `report/media/layout_legend.pdf` | static file |
| Figure 2 | `report/figures/fig4_budget_2m.pdf` | `--only 4` (needs only `report/data`) |
| Figure 3 | `report/figures/fig6_secondary_metrics.pdf` | `--only 6` (needs the raw `results/`) |
| Figure 4 | `report/figures/fig2_test_vs_training.pdf` and `report/figures/fig3_carrier_value_loss.pdf` | `--only 2 3` (Figure 4's second panel needs the raw `results/`) |

The slide and video figures are included as static files (`report/figures/slides/`, `report/media/`).

## Repeat the main comparison (2×10⁶ steps, IPPO A vs B, 5 run seeds)

```
set -e
for c in A B; do
  for s in 0 1 2 3 4; do
    python scripts/train_ippo.py --condition "$c" --run-seed "$s" \
      --steps 2000000 --out "results/main/${c}_seed${s}_2000000"
  done
done
python scripts/evaluate_test.py --runs results/main --out results/test
```

One run takes about 11–15 minutes on an Apple M1 Pro (one CPU thread per run; runs can be started in parallel).
Training is deterministic (on the same machine and software versions): rerunning a run seed reproduces `report/data/main/<run>/eval.csv` exactly, and
`results/test/summary.json` should equal `report/data/test/summary.json`. The evaluation takes about 7 minutes.

## Smoke test (under 5 minutes)

```bash
python scripts/train_ippo.py --condition A --run-seed 0 --steps 20000 --out /tmp/smoke/A_seed0
python scripts/evaluate_test.py --runs /tmp/smoke --out /tmp/smoke-test --n-seeds 2
```

## Repository structure

```
src/envs/      environment wrappers: core (TA-RWARE setup, team reward), actions (action mapping, masks),
               decisions (decision points, claim rule), status (phases), observations (observation and messages),
               metrics, state (global state for the MAPPO critic)
src/agents/    ippo, macro (decision-level transitions, GAE), ppo, networks; scripted and heuristic references;
               runner; test_eval (test evaluation and comparisons); budget, headroom, choice_stats, critic_ev, d32_eval
src/viz/       report_data (figure numbers and cross-checks), divergence (critic-divergence helpers)
scripts/       train_ippo.py, evaluate_test.py, evaluate_p2.py, evaluate_mappo.py, run_d32.sh, evaluate_d32.py,
               pilot.py, headroom_pilot.py, budget_check.py, plot_report_figures.py
scripts/checks/  distance_probe.py, carrier_diagnosis.py (§4.4.4); critic_divergence_*.py (§4.6.2-4.6.3)
report/data/   archived result files with SHA256SUMS (see its README)
report/figures/  report figures and their plotted numbers (data/, including S7_onsets.csv and S8_end_values.csv);
                 slides/ static slide figures
report/media/  static layout and slide images
tests/         unit and end-to-end tests
```

| report | commands |
|---|---|
| §4.1 pilot and headroom | `python scripts/pilot.py`, `python scripts/headroom_pilot.py` |
| §4.2 training budget | `python scripts/budget_check.py <A eval.csv> <B eval.csv>` (2×10⁶ runs of run seed 0) |
| §4.3–4.4 main comparison, masking | the commands above, then `python scripts/evaluate_p2.py --runs results/main --test results/test --out results/p2` |
| §4.4.4 diagnosis | `python scripts/checks/distance_probe.py`; `python scripts/checks/carrier_diagnosis.py <run folders>` |
| §4.5 MAPPO, E1 | `python scripts/train_ippo.py --critic state ...` (10 runs, `results/mappo/`), `python scripts/evaluate_mappo.py`; `bash scripts/run_d32.sh` (E1 and E2), `python scripts/evaluate_d32.py --part e1` |
| §4.6 long training | `bash scripts/run_d32.sh`, `python scripts/evaluate_d32.py --part e2`; `scripts/checks/critic_divergence_{curves,checkpoints,values,weights,report,s8_data}.py` |

## What is not in the repository

The archive omits checkpoints: model files (`final.pt`, `checkpoints/`), training logs (`train.csv`) and per-episode
records stay in the raw `results/` folder, which is not in the repository. Everything that needs them (Figures 3 and
4b, the diagnosis and critic-divergence scripts, re-evaluating stored models) requires retraining first;
`report/data/` holds the result files the report's numbers come from.
