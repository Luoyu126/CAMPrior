#!/bin/bash
# Route-2 restart (docs/20261130/plan_route2_v2.md §3.2): warm-start pretraining of the DASBS controller on RB-small by
# bridge matching on label pairs (--dasbs_pretrain; x0 uniform, x1 uniform from the KaMIS multi-solutions, target the
# reference endpoint ratio). Network and sampler as 2C (experiments/20261125_dasbs_rbsmall/launch.sh: EncodeProcessDecodeTime2
# controller, width 64, 8 layers, 10 tau-leaping steps in training rollouts / 50 in evaluation, quadratic grid); optimizer
# as DASBS App. C (AdamW, constant lr 1e-3, EMA); the smooth controller cap instead of 2C's ctrl_scale (no temperature
# here). One pretraining per reference: mode sb (log-linear alpha 0.5) or ml (memoryless alpha 0). Validation =
# tau-leaping samples of the pretrained controller (the bridge to the label distribution), greedy decoding.
# Usage: bash experiments/20261130_dasbs_v2/pretrain.sh <gpu> <sb|ml> [seed]   (env EPOCHS, default 100)
set -euo pipefail
EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; EXP_NAME="$(basename "$EXP_DIR")"
REPO="$(cd "$EXP_DIR/../.." && pwd)"
GPU=$1; MODE=$2; SEED=${3:-0}; EPOCHS=${EPOCHS:-100}
case "$MODE" in sb) A=0.5 ;; ml) A=0 ;; *) echo "mode sb|ml"; exit 1 ;; esac
LS=/usr0/home/shengyuf/yunyi/data/rb_small_kamis_multi/matched_kamis_loaderorder.pt
source /usr0/home/shengyuf/yunyi/envs/cam_env.sh
export CAM_WANDB=1
source "$REPO/cam/scripts/env.sh"
export WANDB_DIR="$EXP_DIR" CAM_GRAPH_CACHE=/usr0/home/shengyuf/yunyi/.cache/cam/graphs CUDA_VISIBLE_DEVICES=$GPU
cam_require_gpu
RUN=${EXP_NAME}_pretrain_${MODE}_s${SEED}; OUT="$REPO/runs/experiments/$EXP_NAME/$RUN"
test -e "$OUT/train.log" && { echo "$OUT exists"; exit 1; }
mkdir -p "$OUT"
D=/usr1/shengyuf/MIS
cd "$REPO/cam"
nohup "$CAM_ACCELERATE" launch --mixed_precision=no --num_processes=1 --main_process_port $((29750 + GPU)) main.py \
    --train_path $D/RB_small_train --valid_path $D/RB_small_valid --test_path $D/RB_small_test \
    --problem mis --valid_samples 64 --seed "$SEED" --method DASBS --model EncodeProcessDecodeTime2 \
    --num_h 64 --num_l 8 --samples_per_epoch 4000 --batch_size 40 --num_kp 10 --mini_batch_size 10 \
    --inner_loop_steps 1 --num_tp 10 --num_t 50 --num_k 20 --num_workers 4 \
    --optimizer AdamW --lr 0.001 --grad_clip 1 --lr_scheduler constant --beta 1.2 \
    --epochs "$EPOCHS" --N_anneal "$EPOCHS" --tau0 1 --tau1 1 --patience 1000 --save_every_epoch \
    --dasbs_schedule log_linear --dasbs_gamma 1 --dasbs_alpha "$A" --dasbs_stage 300,0 --dasbs_replicas 2 \
    --dasbs_grid quadratic --dasbs_cap --dasbs_ema 0.999 --dasbs_pretrain "$LS" \
    --do_train --save_dir "$OUT" --wandb_name SLVUL --wandb_run_name "$RUN" > "$OUT/train.log" 2>&1 &
echo "$RUN pid $! gpu $GPU"
