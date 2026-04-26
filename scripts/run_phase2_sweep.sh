#!/usr/bin/env bash
# =============================================================================
# Phase 2 hyperparameter sweep - runs 3 configs sequentially on GPU 0.
#
# Each config trains for 8000 epochs (~1.5h on A6000). Total: ~4.5h.
# Outputs go to:
#   tabdiff/ckpt/default/phase2_gentle/
#   tabdiff/ckpt/default/phase2_medium/
#   tabdiff/ckpt/default/phase2_aggressive/
#
# After all three finish, run `scripts/summarize_phase2_sweep.py` to produce
# the comparison table.
# =============================================================================

set -e

REPO_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
cd "$REPO_ROOT"

GPU=${GPU:-0}
EXTRA_ARGS=${EXTRA_ARGS:-"--no_wandb"}

run_one () {
    NAME=$1
    CONFIG=$2
    echo "============================================================"
    echo "Phase 2 sweep: $NAME  (config: $CONFIG)"
    echo "============================================================"
    cp "tabdiff/configs/$CONFIG" "tabdiff/configs/tabdiff_configs.toml"

    python main.py \
        --dataname default \
        --mode train \
        --gpu "$GPU" \
        --exp_name "phase2_${NAME}" \
        $EXTRA_ARGS
}

run_one gentle     tabdiff_configs_phase2_gentle.toml
run_one medium     tabdiff_configs_phase2_medium.toml
run_one aggressive tabdiff_configs_phase2_aggressive.toml

echo ""
echo "Phase 2 sweep complete. Run:"
echo "  python scripts/summarize_phase2_sweep.py"
echo "to produce the comparison table."
