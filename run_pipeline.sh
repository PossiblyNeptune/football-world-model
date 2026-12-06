#!/usr/bin/env bash
# End-to-end pipeline for the football world-model project (BOXHEAD, state-based, action repeat).
# Run from the project root inside WSL2 with the virtualenv active (see SETUP_WSL2.md).
#
#   bash run_pipeline.sh                    # defaults below
#   QUICK=1 bash run_pipeline.sh            # tiny settings to check that everything runs (minutes)
#   EPISODES=300 SEEDS="0 1 2 3 4" bash run_pipeline.sh
#
# Steps: collect data (skipped if enough episodes exist) -> train world model + BC per seed -> diagnose per seed
#        -> evaluate scripted controllers once -> evaluate learned controllers per seed -> aggregate tables/figures.
# Every step is resumable: finished outputs are skipped. Delete a run folder to redo it.
set -euo pipefail

if [ "${QUICK:-0}" = "1" ]; then
  : "${EPISODES:=18}" "${SEEDS:=0 1}" "${STEPS:=200}" "${EVAL_EPISODES:=3}" "${D:=64}" "${LAYERS:=2}" "${DIAG_STARTS:=2}"
else
  : "${EPISODES:=200}" "${SEEDS:=0 1 2}" "${STEPS:=6000}" "${EVAL_EPISODES:=30}" "${D:=128}" "${LAYERS:=3}" "${DIAG_STARTS:=6}"
fi
# POLAR=1 trains the world model on (range, cos/sin bearing) features instead of raw ego x, y (use separate RUNS_DIR/RESULTS_DIR)
POLAR_FLAG=""; [ "${POLAR:-0}" = "1" ] && POLAR_FLAG="--polar"
: "${REPEAT:=8}" "${DATA_DIR:=data/boxhead_state}" "${RUNS_DIR:=runs}" "${RESULTS_DIR:=results}" "${COLLECT_SEED:=2}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"   # if rendering/EGL errors appear, try: MUJOCO_GL=osmesa
PY="${PYTHON:-python3} -W ignore"
mkdir -p "$DATA_DIR" "$RUNS_DIR" "$RESULTS_DIR"
log() { echo; echo "=== $(date +%H:%M:%S) $*"; }

# 1. data
HAVE=$(find "$DATA_DIR" -maxdepth 1 -name "ep_*.npz" 2>/dev/null | wc -l)   # (not ls: with pipefail it would abort when empty)
if [ "$HAVE" -lt "$EPISODES" ]; then
  log "collecting $EPISODES episodes (have $HAVE)"
  rm -f "$DATA_DIR"/ep_*.npz
  $PY collect_data.py --walker boxhead --episodes "$EPISODES" --policy mix --seed "$COLLECT_SEED" --out "$DATA_DIR"
else
  log "data: $HAVE episodes already in $DATA_DIR, skipping collection"
fi

# 2. train per seed
for S in $SEEDS; do
  WM="$RUNS_DIR/bh_r${REPEAT}_s$S"; BC="$RUNS_DIR/bc_aim_s$S"
  if [ ! -f "$WM/metrics.json" ]; then
    log "world model seed $S"
    $PY src/train_world_model.py --data "boxhead:$DATA_DIR" --out "$WM" --seed "$S" --steps "$STEPS" \
        --repeat "$REPEAT" --d "$D" --layers "$LAYERS" --eval_every "$STEPS" --ckpt_every "$STEPS" --resume $POLAR_FLAG
  fi
  if [ ! -f "$BC/metrics.json" ]; then
    log "behaviour cloning seed $S"
    $PY src/train_bc.py --data "$DATA_DIR" --kinds "${BC_KINDS:-aim}" --out "$BC" --seed "$S"
  fi
  if [ ! -f "$WM/diagnose.json" ]; then
    log "diagnostic seed $S"
    $PY diagnose_model.py --run "$WM" --starts "$DIAG_STARTS" --H 10
  fi
done

# 3. evaluation
if [ ! -f "$RESULTS_DIR/scripted.json" ]; then
  log "scripted controllers ($EVAL_EPISODES episodes)"
  $PY eval_in_sim.py --walker boxhead --controllers random,sticky,chase,aim --episodes "$EVAL_EPISODES" --out "$RESULTS_DIR/scripted.json"
fi
for S in $SEEDS; do
  if [ ! -f "$RESULTS_DIR/eval_s$S.json" ]; then
    log "learned controllers seed $S"
    $PY eval_in_sim.py --walker boxhead --controllers "${CONTROLLERS:-bc,mpc,mpc_head}" --bc "$RUNS_DIR/bc_aim_s$S/bc.pt" \
        --run "$RUNS_DIR/bh_r${REPEAT}_s$S" --episodes "$EVAL_EPISODES" --out "$RESULTS_DIR/eval_s$S.json"
  fi
done

# 4. aggregate
log "aggregating"
$PY aggregate_results.py --results "$RESULTS_DIR" --runs "$RUNS_DIR" --out "$RESULTS_DIR"
log "done: see $RESULTS_DIR/SUMMARY.md"
