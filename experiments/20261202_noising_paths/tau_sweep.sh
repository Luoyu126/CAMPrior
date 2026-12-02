#!/bin/bash
# RLSA-temperature sweep for arm 3 (docs/20261202/plan_noising_paths.md §6): trajectories at tau0 in {0.3, 1.0, 3.0}
# with fixed checkpoints (RLSA steps 0..24 one by one, then 25 points evenly in (25, 3000]), 256 chains, 3000 steps,
# at most 128 kept per graph; then a 100-epoch run of arm 3 (the denoiser trained on the reversed RLSA transitions) for
# each tau0, 3 GPUs each. No controls (user 12-02): compare with the existing arm 1 / arm 3 results.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO/cam"
D=/usr0/home/shengyuf/yunyi/data/rb_small_rlsa_traj; PY=/home/shengyuf/yunyi/envs/cam/bin/python
CK=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,144,263,382,501,620,739,858,977,1096,1215,1334,1453,1572,1691,1810,1929,2048,2167,2286,2405,2524,2643,2762,2881,3000
for t in 0.3 1.0 3.0; do
  for s in 0 1 2 3 4 5 6 7 8 9; do
    CUDA_VISIBLE_DEVICES=$s $PY scripts/sb/rlsa_trajectories.py --graphs /usr1/shengyuf/MIS/RB_small_train \
      --out $D/tau${t}_k256_shard$s.pt --k 256 --steps 3000 --tau0 $t --max_keep 128 --seed 3 --checkpoints $CK \
      --shard $s --num_shards 10 > $D/tau${t}_shard$s.log 2>&1 &
  done
  wait
  $PY scripts/sb/rlsa_trajectories.py --out $D/tau${t}_k256.pt --merge $(for s in 0 1 2 3 4 5 6 7 8 9; do echo $D/tau${t}_k256_shard$s.pt; done)
done
cd "$REPO"; L=experiments/20261202_noising_paths/launch.sh
export EPOCHS=100
TRAJ=$D/tau0.01_k256.pt TAG=e100tau0.01 bash $L 0,1 rlsa 0
TRAJ=$D/tau0.3_k256.pt TAG=e100tau0.3 bash $L 2,3 rlsa 0
TRAJ=$D/tau1.0_k256.pt TAG=e100tau1.0 bash $L 4,5 rlsa 0
TRAJ=$D/tau3.0_k256.pt TAG=e100tau3.0 bash $L 6,7 rlsa 0
TRAJ=$D/tau0.01_k256.pt TAG=e100tau0.01 bash $L 8,9 fm 0
