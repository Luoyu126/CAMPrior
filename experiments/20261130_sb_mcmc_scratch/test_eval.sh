#!/bin/bash
# Test-set evaluation of one run (user 11-30: report the three from-scratch groups on the 1000 test graphs). Waits until
# the run's anchor evaluations (eval_run.sh) are done, then evaluates best.pt (selected on the validation set) on the test
# set with the D3PM posterior sampler at 50 / 10 / 5 steps (docs/20261130/decision_sb_sampler.md) and renoise 50 steps for
# reference; best of 20, evaluation seed 0. Existing results are skipped.
# Usage: bash experiments/20261130_sb_mcmc_scratch/test_eval.sh <gpu> <run name> <omega>
set -uo pipefail
EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$EXP_DIR/../.." && pwd)"
GPU=$1; RUN="$REPO/runs/experiments/$(basename "$EXP_DIR")/$2"; W=$3
EV="$REPO/experiments/20261125_sbdifusco_rbsmall/evaluate.sh"
while [ ! -f "$RUN/anchor_posterior_t50_seed100_result.txt" ]; do sleep 120; done
for spec in "posterior 50" "posterior 10" "posterior 5" "renoise 50"; do
    set -- $spec
    [ -f "$RUN/test_$1_t$2_seed0_result.txt" ] && continue
    bash "$EV" "$GPU" "$RUN" test "$1" "$2" 0 --sb_coupling --sb_omega "$W"
done
echo "$(date '+%F %T') $(basename "$RUN") test evaluations done"
