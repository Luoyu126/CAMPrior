#!/bin/bash
# Noising-path comparison (docs/20261202/plan_noising_paths.md): one arm, one seed. Shengyu's sb_rlsa settings
# (CAM4CO experiments/sb_rb_small): 50 epochs x 4000 graphs, global batch 40, 4 noising trajectories per graph, all 50
# steps trained, AdamW 2e-4 cosine decay, weight decay 1e-4, 8 layers x 64, no time input (EncodeProcessDecode),
# best.pt on 64 validation graphs (20 chains). The global batch is split over the listed GPUs (DDP). After training,
# best.pt is evaluated on the 1000 test graphs (evaluate.sh).
# Env: EPOCHS (default 50), TRAJ (trajectory / start-point file, default the 64-chain one), TAG (run name suffix),
#      MODEL (default EncodeProcessDecode), EXTRA (extra main.py arguments), NOEVAL=1 (no test evaluation, e.g. for F).
# Usage: bash experiments/20261202_noising_paths/launch.sh <gpu list, e.g. 0,1> <fm|antirlsa|rlsa> <seed>
set -euo pipefail
EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; EXP_NAME="$(basename "$EXP_DIR")"
REPO="$(cd "$EXP_DIR/../.." && pwd)"
GPU=$1; ARM=$2; SEED=$3
NP=$(echo "$GPU" | tr ',' '\n' | wc -l); BS=$((40 / NP))
TRAJ=${TRAJ:-/usr0/home/shengyuf/yunyi/data/rb_small_rlsa_traj/k64_s3000.pt}; EPOCHS=${EPOCHS:-50}
test -f "$TRAJ" || { echo "missing $TRAJ"; exit 1; }
source /usr0/home/shengyuf/yunyi/envs/cam_env.sh
export CAM_WANDB=1
source "$REPO/cam/scripts/env.sh"
export WANDB_DIR="$EXP_DIR" CAM_GRAPH_CACHE=/usr0/home/shengyuf/yunyi/.cache/cam/graphs CUDA_VISIBLE_DEVICES=$GPU
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
cam_require_gpu
RUN=${EXP_NAME}_${ARM}_s${SEED}${TAG:+_$TAG}; OUT="$REPO/runs/experiments/$EXP_NAME/$RUN"
test -e "$OUT/train.log" && { echo "$OUT exists"; exit 1; }
mkdir -p "$OUT"
D=/usr1/shengyuf/MIS
cd "$REPO/cam"
nohup bash -c "\"$CAM_ACCELERATE\" launch --mixed_precision=no --num_processes=$NP --main_process_port $((29700 + ${GPU%%,*})) main.py \
    --train_path $D/RB_small_train --valid_path $D/RB_small_valid --test_path $D/RB_small_test \
    --problem mis --valid_samples 64 --seed $SEED --method NoisePath --model ${MODEL:-EncodeProcessDecode} --num_h 64 --num_l 8 \
    --num_tp 50 --num_kp 4 --num_k 20 --batch_size $BS --epochs $EPOCHS --lr 2e-4 --optimizer AdamW --weight_decay 1e-4 \
    --lr_scheduler cosine-decay --patience 1000 --use_activation_checkpoint --num_workers 4 \
    --np_noise $ARM --np_traj $TRAJ --save_every_epoch ${EXTRA:-} \
    --do_train --save_dir \"$OUT\" --wandb_name SLVUL --wandb_run_name $RUN > \"$OUT/train.log\" 2>&1 \
  && { [ -n \"${NOEVAL:-}\" ] || bash \"$EXP_DIR/evaluate.sh\" ${GPU%%,*} \"$OUT\" > \"$OUT/test.log\" 2>&1; }" > /dev/null 2>&1 &
echo "$RUN pid $! gpu $GPU (batch $BS per GPU)"
