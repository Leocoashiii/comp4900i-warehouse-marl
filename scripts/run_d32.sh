#!/bin/bash
# Trains E1 (IPPO-B whose critic sees no messages, 5 runs, 2x10^6 steps; Report §4.5) and E2 (IPPO/MAPPO A/B, 20 runs,
# 2x10^7 steps, 8 in parallel; Report §4.6). Run from the repository root (e.g. nohup bash scripts/run_d32.sh &);
# needs a clean working tree and no existing results/e1, results/e2. Interpreter: $PYTHON (default python).
set -u
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"

L_E2=20000000            # long-training length
E2_PARALLEL=8
ALL_CKPTS="2000000 5000000 10000000 20000000 30000000"   # test points; only those <= L_E2 are used

if [ -n "$(git status --porcelain)" ]; then
    echo "working tree is not clean; commit first"; git status --short; exit 1
fi
for d in results/e1 results/e2; do
    if [ -e "$d" ]; then echo "$d already exists; move it away first"; exit 1; fi
done

write_commit() {  # same format as results/main/commit.txt
    { git rev-parse HEAD; echo "git status --porcelain: clean"; date; } > "$1/commit.txt"
}

# ------------------------------------------------------------------ E1
mkdir -p results/e1
write_commit results/e1
echo "$(date) E1 start" | tee -a results/e1/batches.log
for s in 0 1 2 3 4; do
    (
        out=results/e1/B_seed${s}_2000000
        $PY scripts/train_ippo.py --critic local_nomsg --condition B --run-seed $s --steps 2000000 --out $out \
            > results/e1/B_seed${s}.log 2>&1
        echo "$(date) done $out exit $?" >> results/e1/batches.log
    ) &
done
wait
echo "$(date) E1 finished" | tee -a results/e1/batches.log

# ------------------------------------------------------------------ E2
CKPTS=""
for c in $ALL_CKPTS; do
    if [ "$c" -le "$L_E2" ]; then CKPTS="$CKPTS $c"; fi
done
mkdir -p results/e2/ippo results/e2/mappo
write_commit results/e2
echo "$(date) E2 start: L_E2 = $L_E2, checkpoints:$CKPTS, $E2_PARALLEL in parallel" | tee -a results/e2/batches.log

run_one() {  # critic condition run_seed
    local folder=ippo
    [ "$1" = "state" ] && folder=mappo
    local out=results/e2/$folder/${2}_seed${3}_${L_E2}
    $PY scripts/train_ippo.py --critic "$1" --condition "$2" --run-seed "$3" --steps "$L_E2" \
        --late-eval-interval 500000 --late-eval-from 2000000 --checkpoint-steps $CKPTS --out "$out" \
        > "$out.log" 2>&1
    echo "$(date) done $out exit $?" >> results/e2/batches.log
}
export -f run_one
export PY L_E2 CKPTS

# queue order: by run seed, then IPPO-A, IPPO-B, MAPPO-A, MAPPO-B
for s in 0 1 2 3 4; do
    for job in "local A" "local B" "state A" "state B"; do echo "$job $s"; done
done | xargs -P "$E2_PARALLEL" -L 1 bash -c 'run_one "$@"' _
echo "$(date) E2 finished" | tee -a results/e2/batches.log
