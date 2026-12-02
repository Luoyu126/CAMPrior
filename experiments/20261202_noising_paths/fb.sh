#!/bin/bash
# Arm 3b (docs/20261202/plan_noising_paths.md §7): noising network F learned on high-temperature RLSA (tau0 = 1.0)
# trajectories, then the denoiser B warm-started from arm 3 (200 epochs) and trained on F's noising paths from
# low-temperature RLSA solutions (tau0 = 0.01), half of the (graph, column) pairs using the stored low-temperature
# trajectories instead. Both stop early on the moving average of their validation objective (--ma_stop).
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
D=/usr0/home/shengyuf/yunyi/data/rb_small_rlsa_traj; L=experiments/20261202_noising_paths/launch.sh
R=/usr0/home/shengyuf/yunyi/np_runs   # symlink without spaces: paths go through EXTRA, which launch.sh does not quote
until [ -f $D/tau0.01_k256.pt ] && [ -f $D/valid200_tau1.0.pt ]; do sleep 60; done
FRUN=$R/20261202_noising_paths_rlsa_s0_F_tau1.0
EPOCHS=50 MODEL=EncodeProcessDecodeTime2 NOEVAL=1 TRAJ=$D/tau1.0_k256.pt TAG=F_tau1.0 \
  EXTRA="--np_role noise --np_valid_traj $D/valid200_tau1.0.pt --ma_stop 3,0.0005,3" bash $L 0,1,2 rlsa 0
until grep -aqE "Early stop|^Epoch: 49 |Traceback" $FRUN/train.log 2>/dev/null; do sleep 60; done; sleep 90
grep -aq Traceback $FRUN/train.log && { echo "F failed"; exit 1; }
EPOCHS=200 TRAJ=$D/tau0.01_k256.pt TAG=B_Ftau1.0 \
  EXTRA="--np_noiser $FRUN/best.pt --np_real_frac 0.5 --ma_stop 10,0.03,10 --checkpoint $R/20261202_noising_paths_rlsa_s0_e200k256/best.pt" \
  bash $L 0,1,2 learned 0
