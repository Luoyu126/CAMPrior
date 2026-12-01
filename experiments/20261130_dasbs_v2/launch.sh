#!/bin/bash
# Route-2 restart, R1 / R2 (docs/20261130/plan_route2_v2.md §3-4): DASBS on RB-small with the rolling buffer, the
# smooth controller cap, piecewise-constant temperature, low lr at low tau, EMA, warm-started from the pretrained
# controller (pretrain.sh, same reference). Network, sampler, energy (beta 1.2) as 2C. Temperatures start at 2 (not 20):
# the warm-started sampler is already near-feasible and a near-uniform high-temperature target would undo it.
# Modes: sb (log-linear alpha 0.5, controller 200 + corrector 100 iterations per stage) or ml (memoryless, controller only).
# Env: TAUS (default 2,1,0.5,0.2,0.1,0.05), STAGE (epochs per temperature, default 20), BUF (default 32), REFRESH
#      (default 0.3), INIT (checkpoint, default the pretrain run's last EMA epoch of the same mode), TAG,
#      LOSS (controller loss am | dm, default am; dm = ctrl-DM with importance weights, mode ml and BUF=0 only).
#      KP (chains per graph per rollout, default 10), BS (graphs per batch, default 40), SPE (graphs per epoch, default 4000).
# Usage: bash experiments/20261130_dasbs_v2/launch.sh <gpu or comma list (one process per GPU)> <sb|ml> [seed]
set -euo pipefail
EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; EXP_NAME="$(basename "$EXP_DIR")"
REPO="$(cd "$EXP_DIR/../.." && pwd)"
GPU=$1; MODE=$2; SEED=${3:-0}; NP=$(echo "$GPU" | tr "," "\n" | wc -l)
TAUS=${TAUS:-2,1,0.5,0.2,0.1,0.05}; STAGE=${STAGE:-20}; BUF=${BUF:-32}; REFRESH=${REFRESH:-0.3}
NT=$(echo "$TAUS" | tr ',' '\n' | wc -l); EPOCHS=$((NT * STAGE))
case "$MODE" in sb) REF=(--dasbs_alpha 0.5 --dasbs_stage 200,100) ;; ml) REF=(--dasbs_alpha 0 --dasbs_stage 300,0) ;; *) echo "mode sb|ml"; exit 1 ;; esac
INIT=${INIT:-$REPO/runs/experiments/$EXP_NAME/${EXP_NAME}_pretrain_${MODE}_s0/epoch_0099.pt}
test -f "$INIT" || { echo "missing $INIT"; exit 1; }
source /usr0/home/shengyuf/yunyi/envs/cam_env.sh
export CAM_WANDB=1
source "$REPO/cam/scripts/env.sh"
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1   # multi-GPU: without these the DDP processes segfault at start on this machine
export WANDB_DIR="$EXP_DIR" CAM_GRAPH_CACHE=/usr0/home/shengyuf/yunyi/.cache/cam/graphs CUDA_VISIBLE_DEVICES=$GPU
cam_require_gpu
RUN=${EXP_NAME}_${MODE}_s${SEED}${TAG:+_$TAG}; OUT="$REPO/runs/experiments/$EXP_NAME/$RUN"
test -e "$OUT/train.log" && { echo "$OUT exists"; exit 1; }
mkdir -p "$OUT"
D=/usr1/shengyuf/MIS
cd "$REPO/cam"
nohup "$CAM_ACCELERATE" launch --mixed_precision=no --num_processes=$NP --main_process_port $((29850 + ${GPU%%,*})) main.py \
    --train_path $D/RB_small_train --valid_path $D/RB_small_valid --test_path $D/RB_small_test \
    --problem mis --valid_samples 64 --seed "$SEED" --method DASBS --model EncodeProcessDecodeTime2 \
    --num_h 64 --num_l 8 --samples_per_epoch ${SPE:-4000} --batch_size ${BS:-40} --num_kp ${KP:-10} --mini_batch_size 10 \
    --inner_loop_steps 1 --num_tp 10 --num_t 50 --num_k 20 --num_workers 4 \
    --optimizer AdamW --lr 0.001 --grad_clip 1 --lr_scheduler constant --beta 1.2 \
    --epochs "$EPOCHS" --N_anneal "$EPOCHS" --tau0 1 --tau1 1 --patience 1000 --save_every_epoch \
    --dasbs_schedule log_linear --dasbs_gamma 1 "${REF[@]}" --dasbs_replicas 2 --dasbs_corrector_time zero \
    --dasbs_grid quadratic --dasbs_cap --dasbs_ema 0.999 --dasbs_rescale_overflow \
    --dasbs_buffer "$BUF" --dasbs_refresh "$REFRESH" --dasbs_tau_steps "$TAUS" --dasbs_stage_epochs "$STAGE" \
    --dasbs_lr_low 0.0005 --dasbs_lr_low_tau 2 --checkpoint "$INIT" --dasbs_ctrl_loss "${LOSS:-am}" \
    --do_train --save_dir "$OUT" --wandb_name SLVUL --wandb_run_name "$RUN" > "$OUT/train.log" 2>&1 &
echo "$RUN pid $! gpu $GPU"
