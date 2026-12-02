#!/bin/bash
# Test evaluation of one noising-path run: best.pt (or CKPT=epoch_00xx) on the 1000 RB-small test graphs, 50 reverse
# steps, best of 20 chains, greedy decoding, seed 0; per-graph results next to the checkpoint. Per-chain dump with
# CAM_CHAIN_DUMP is not wired for this solver.
# STEPS=k (default 50): run only k reverse steps from the uniform state (no time input, so this truncates the
# trained 50-step chain; the last step is kept soft as usual).
# Usage: bash experiments/20261202_noising_paths/evaluate.sh <gpu> <run dir>
set -uo pipefail
EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$EXP_DIR/../.." && pwd)"
GPU=$1; OUT=$2; CK=${CKPT:-best}
source /usr0/home/shengyuf/yunyi/envs/cam_env.sh
source "$REPO/cam/scripts/env.sh"
export CAM_GRAPH_CACHE=/usr0/home/shengyuf/yunyi/.cache/cam/graphs
D=/usr1/shengyuf/MIS
K=${STEPS:-50}; TAG=test_t${K}_seed0${CKPT:+_$CKPT}
cd "$REPO/cam" && CUDA_VISIBLE_DEVICES=$GPU "$CAM_PYTHON" main.py --train_path $D/RB_small_train \
    --valid_path $D/RB_small_valid --test_path $D/RB_small_test --problem mis --seed 0 --method NoisePath \
    --model EncodeProcessDecode --num_h 64 --num_l 8 --num_tp $K --num_k 20 --batch_size 1 --num_workers 4 \
    --checkpoint "$OUT/$CK.pt" --save_dir "$OUT" --log_file "$OUT/${TAG}_result.txt" --wandb_name SLVUL \
    --wandb_run_name "$(basename "$OUT")" > "$OUT/$TAG.log" 2>&1
echo "$(date '+%F %T') $(basename "$OUT") $TAG $(grep -h 'Avg. size' "$OUT/${TAG}_result.txt" 2>/dev/null)"
