# Archived results used in the report

The raw `results/` folder (checkpoints, `final.pt`, `train.csv`, per-episode records) is not in the repository. This
folder holds the small result files that the report's tables, numbers and Figures 2 and 4 are built from, copied
byte for byte from `results/`. Check them with

    shasum -a 256 -c SHA256SUMS        # Linux: sha256sum -c SHA256SUMS

Every `commit.txt` records the commit the files were produced at (with a clean `git status`); those commits are in
the repository history.

| folder | report | content | produced by |
|---|---|---|---|
| `pilot/` | §4.1 | `summary.json`: heuristic, scripted-A, scripted-B at R = 2 and R = 3, 20 pilot episodes each (seeds 30000–30019) | `scripts/pilot.py` |
| `headroom/` | §4.1 | `summary.json`, `commit.txt`: the three references in settings S0, S1, S2 and the headroom table | `scripts/headroom_pilot.py` |
| `main/` | §4.2–4.4 | IPPO A and B, run seeds 0–4, 2×10⁶ steps: `<run>/config.json`, `<run>/eval.csv` (validation every 10⁵ steps on seeds 10000–10019), `commit.txt` | `scripts/train_ippo.py` |
| `test/` | §4.3–4.4 | `summary.json`, `commit.txt`: main runs and references on the test seeds 20000–20099, B vs A, B vs B with messages masked | `scripts/evaluate_test.py` |
| `p2/` | §4.4 | `summary.json`, `commit.txt`: per-receiver message masking (picker only / carriers only muted) | `scripts/evaluate_p2.py` |
| `diagnosis/` | §4.4.4 | `distance_probe.txt`: supervised probe accuracies (request 266 and deliver 252 test samples) | `scripts/checks/distance_probe.py` |
| `mappo/`, `mappo_test/` | §4.5 | MAPPO A and B runs (same layout as `main/`) and their test evaluation (`summary.json`, `commit.txt`) | `scripts/train_ippo.py --critic state`, `scripts/evaluate_mappo.py` |
| `e1/`, `e1_test/` | §4.5 | IPPO-B with a critic that does not see the messages (E1), runs and test evaluation | `scripts/run_d32.sh`, `scripts/evaluate_d32.py --part e1` |
| `e2/`, `e2_test/` | §4.6 | long training (E2): IPPO and MAPPO, A and B, 2×10⁷ steps (`e2/{ippo,mappo}/<run>/`, validation every 10⁵ steps to 2×10⁶, then every 5×10⁵), and the test evaluation at 2/5/10/20×10⁶ | `scripts/run_d32.sh`, `scripts/evaluate_d32.py --part e2` |

## Where the §4.1 numbers are

In `pilot/summary.json` every metric is `[mean, SD]` over the 20 pilot episodes; in `headroom/summary.json` the list
`headroom` has one entry per setting and R.

| report | file | field | stored value |
|---|---|---|---|
| 583 / 9 (waiting agent-steps per episode, carriers / picker) | `pilot/summary.json` | `"scripted-A R=2"` → `waiting_carriers[0]`, `waiting_picker[0]` | 583.15, 9.4 |
| 12.4 / 12.6 (scripted-A deliveries at R = 2 / R = 3) | `pilot/summary.json` | `"scripted-A R=2"` → `deliveries[0]`, `"scripted-A R=3"` → `deliveries[0]` | 12.45, 12.55 (one decimal: 12.4, 12.6) |
| 6.2% / 7.4% (relative headroom H / scripted-A) | `headroom/summary.json` | `headroom[]` entry with `setting` S1, `R` 2 → `relative`; entry with `setting` S2, `R` 3 → `relative` | 0.0617, 0.0741 |

## Other numbers quoted in §4.4.4–4.6

- Deliver-nearest fractions at 2×10⁶ (IPPO-A 18.4%, IPPO-B 23.3%, MAPPO-A 18.7%): `e2_test/summary.json` →
  `choice_means/<learner>/2000000/deliver/mean`; MAPPO-A also `mappo_test/summary.json` → `criterion_d/mappo_mean`.
- Long training: test means per point `e2_test/summary.json` → `points_table/sample/<learner>/<step>/mean`;
  B − A per point `per_point/IPPO/<step>/b_vs_a/welch/diff`; per-seed values `per_point/<learner>/<step>/b_vs_a/{A,B}`.
- The logged-vs-exact KL comparison of §4.4.4 comes from `scripts/checks/carrier_diagnosis.py`, which needs the raw
  checkpoints (not archived).
