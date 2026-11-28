#!/bin/bash
# D4 of docs/20261128/plan_route1prime.md (rules fixed in docs/20261128/status_route1prime.md, "D2–D4 的预先决定"): per end
# distribution pi_B three runs with the D1 settings -- DSBM omega 0.35 (IMF initialisation), frozen closed-form coupling
# omega 0.35, frozen independent coupling omega 0 (the SL of that pi_B) -- aligned to the same number of iterations.
# Usage: bash experiments/20261128_dsbm_rbsmall/d4.sh <name> <label set> <omega-0.35 potentials> <gpu,gpu (DSBM)> <gpu (both frozen)>
set -euo pipefail
E="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$E/../.." && pwd)"
NAME=$1; LS=$2; G=$3; GD=$4; GF=$5
test -f "$LS" && test -f "$G" || { echo "missing $LS or $G"; exit 1; }
bash "$E/launch.sh" "d4_${NAME}_dsbm_w0.35" --mode dsbm --omega 0.35 --label_set "$LS" --gpus "$GD"
bash "$E/launch.sh" "d4_${NAME}_frozen_w0.35" --mode frozen --omega 0.35 --label_set "$LS" --logg "$G" --gpus "$GF"
bash "$E/launch.sh" "d4_${NAME}_frozen_w0" --mode frozen --omega 0 --label_set "$LS" --gpus "$GF"
L="$REPO/runs/experiments/20261128_dsbm_rbsmall"
nohup bash "$E/align.sh" "d4_${NAME}_dsbm_w0.35" "d4_${NAME}_frozen_w0.35" "d4_${NAME}_frozen_w0" > "$L/align_d4_$NAME.log" 2>&1 &
echo "$NAME align pid $!"
