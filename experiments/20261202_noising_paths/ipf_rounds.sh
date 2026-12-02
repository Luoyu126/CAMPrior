#!/bin/bash
# Alternating training of the noising network F and the denoiser B with an annealed RLSA reference
# (docs/20261202/plan_noising_paths.md §8, user 12-02).
#   round 0: F_0 on the reversed tau = 3.0 RLSA trajectories only (from scratch, 15 epochs)
#   round k = 1..8 (tau_k = 3.0 2.0 1.5 1.0 0.6 0.3 0.1 0.01, RLSA share rho_k = 0.8 0.75 0.7 0.6 0.55 0.5 0.5 0.5):
#     B_k: 20 epochs; share rho_k of (graph, column) pairs use stored tau_k RLSA trajectories, the rest are paths of
#          F_{k-1} from low-temperature (tau = 0.01) RLSA solutions; no time input; from scratch at k = 1, otherwise
#          from B_{k-1} (raw weights)
#     F_k: 10 epochs; share rho_k stored tau_k RLSA trajectories reversed, the rest paths of B_k (T - 1 steps from a
#          uniform state, then greedy decoding) reversed; time input; from F_{k-1}
#   all: AdamW constant lr 1e-4, parameter EMA 0.999 (evaluation, partner networks and B's validation use the EMA of
#   the last epoch), 3 GPUs, global batch 39. Rounds stop early when the mean validation MIS of B's last 5 epochs has not
#   improved for 2 rounds. Afterwards the last B and the best-round B are evaluated on the test set.
# Missing RLSA trajectory files (tau 2.0, 1.5, 0.6, 0.1) are generated on GPUs 3-9 at the start.
# Usage: bash experiments/20261202_noising_paths/ipf_rounds.sh <gpu list, e.g. 0,1,2>
set -uo pipefail
EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$EXP_DIR/../.." && pwd)"
GPU=$1; NP=$(echo "$GPU" | tr ',' '\n' | wc -l); BS=$((40 / NP))
D=/usr0/home/shengyuf/yunyi/data/rb_small_rlsa_traj; M=/usr1/shengyuf/MIS
OUTROOT="$REPO/runs/experiments/20261202_noising_paths/ipf"; mkdir -p "$OUTROOT"
TAUS=(3.0 2.0 1.5 1.0 0.6 0.3 0.1 0.01); RHOS=(0.8 0.75 0.7 0.6 0.55 0.5 0.5 0.5)
CK=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,144,263,382,501,620,739,858,977,1096,1215,1334,1453,1572,1691,1810,1929,2048,2167,2286,2405,2524,2643,2762,2881,3000
source /usr0/home/shengyuf/yunyi/envs/cam_env.sh
source "$REPO/cam/scripts/env.sh"
export WANDB_MODE=disabled CAM_GRAPH_CACHE=/usr0/home/shengyuf/yunyi/.cache/cam/graphs NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
cd "$REPO/cam"

gen() {   # trajectories for one temperature on GPUs 3-9 (7 shards)
  local t=$1
  [ -f $D/tau${t}_k256.pt ] && return
  for s in 0 1 2 3 4 5 6; do
    CUDA_VISIBLE_DEVICES=$((s + 3)) "$CAM_PYTHON" scripts/sb/rlsa_trajectories.py --graphs $M/RB_small_train \
      --out $D/tau${t}_k256_shard$s.pt --k 256 --steps 3000 --tau0 $t --max_keep 128 --seed 3 --checkpoints $CK \
      --shard $s --num_shards 7 > $D/tau${t}_shard$s.log 2>&1 &
  done
  wait
  "$CAM_PYTHON" scripts/sb/rlsa_trajectories.py --out $D/tau${t}_k256.pt --merge $(for s in 0 1 2 3 4 5 6; do echo $D/tau${t}_k256_shard$s.pt; done)
}
( for t in 2.0 1.5 0.6 0.1; do gen $t; done ) > "$OUTROOT/gen.log" 2>&1 &

run() {   # run <out dir> <epochs> <model> <extra args...>
  local out=$1 ep=$2 model=$3; shift 3
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES=$GPU "$CAM_ACCELERATE" launch --mixed_precision=no --num_processes=$NP \
    --main_process_port $((29600 + ${GPU%%,*})) main.py \
    --train_path $M/RB_small_train --valid_path $M/RB_small_valid --test_path $M/RB_small_test \
    --problem mis --valid_samples 64 --seed 0 --method NoisePath --model $model --num_h 64 --num_l 8 \
    --num_tp 50 --num_kp 4 --num_k 20 --batch_size $BS --epochs $ep --lr 1e-4 --optimizer AdamW --weight_decay 1e-4 \
    --lr_scheduler constant --patience 1000 --use_activation_checkpoint --num_workers 4 --np_ema 0.999 \
    --save_every_epoch "$@" --do_train --save_dir "$out" > "$out/train.log" 2>&1
  grep -aq Traceback "$out/train.log" && { echo "$(date '+%F %T') FAILED $out"; exit 1; }
  echo "$(date '+%F %T') done $out"
}
last() { printf '%s/epoch_%04d%s.pt' "$1" $(($2 - 1)) "${3:-}"; }   # last <dir> <epochs> [_raw]
valmean() { grep -aoE '^Epoch: [0-9]+ eval/object: -[0-9.]+' "$1/train.log" | tail -5 | awk '{s += -$4} END {printf "%.4f", s / NR}'; }

# round 0
F="$OUTROOT/F0"
run "$F" 15 EncodeProcessDecodeTime2 --np_role noise --np_noise rlsa --np_traj $D/tau3.0_k256.pt --np_valid_traj $D/valid200_tau1.0.pt
FE=15
best=-1; bestk=0; stall=0; B=""; BE=20
for k in 1 2 3 4 5 6 7 8; do
  t=${TAUS[$((k - 1))]}; rho=${RHOS[$((k - 1))]}
  until [ -f $D/tau${t}_k256.pt ]; do sleep 60; done
  Bprev=$B; B="$OUTROOT/B$k"
  init=(); [ -n "$Bprev" ] && init=(--checkpoint "$(last "$Bprev" $BE _raw)")
  run "$B" $BE EncodeProcessDecode --np_noise learned --np_noiser "$(last "$F" $FE)" --np_traj $D/tau${t}_k256.pt \
      --np_start $D/tau0.01_k256.pt --np_real_frac $rho ${init[@]+"${init[@]}"}
  v=$(valmean "$B"); echo "round $k tau $t rho $rho: B validation (last 5 epochs) $v"
  if awk "BEGIN {exit !($v > $best + 0.03)}"; then best=$v; bestk=$k; stall=0; else stall=$((stall + 1)); fi
  [ $stall -ge 2 ] && { echo "stop: no improvement for 2 rounds"; break; }
  Fprev=$F; F="$OUTROOT/F$k"
  run "$F" 10 EncodeProcessDecodeTime2 --np_role noise --np_noise rlsa --np_traj $D/tau${t}_k256.pt \
      --np_valid_traj $D/valid200_tau1.0.pt --np_partner "$(last "$B" $BE)" --np_real_frac $rho \
      --checkpoint "$(last "$Fprev" $FE _raw)"
  FE=10
done
echo "best round $bestk (validation $best); last round $k"
for kk in $k $bestk; do
  CUDA_VISIBLE_DEVICES=${GPU%%,*} "$CAM_PYTHON" main.py --train_path $M/RB_small_train --valid_path $M/RB_small_valid \
    --test_path $M/RB_small_test --problem mis --seed 0 --method NoisePath --model EncodeProcessDecode --num_h 64 --num_l 8 \
    --num_tp 50 --num_k 20 --batch_size 1 --num_workers 4 --checkpoint "$(last "$OUTROOT/B$kk" $BE)" \
    --save_dir "$OUTROOT/B$kk" --log_file "$OUTROOT/B$kk/test_t50_seed0_result.txt" > "$OUTROOT/B$kk/test.log" 2>&1
  echo "B$kk test: $(grep 'Avg. size' "$OUTROOT/B$kk/test_t50_seed0_result.txt")"
done
