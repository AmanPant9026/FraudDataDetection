#!/usr/bin/env bash
# ==========================================================================
# Phase 2 v2 sweep: normalized medium + normalized gentle + batch composition.
# Sequential runs. Total ~4.5h on A6000.
# ==========================================================================

set -e

REPO_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
cd "$REPO_ROOT"

GPU=${GPU:-0}
EXTRA_ARGS=${EXTRA_ARGS:-"--no_wandb"}

run_one () {
    NAME=$1
    CONFIG=$2
    echo "============================================================"
    echo "Phase 2 v2: $NAME  (config: $CONFIG)"
    echo "============================================================"
    cp "tabdiff/configs/$CONFIG" "tabdiff/configs/tabdiff_configs.toml"
    python main.py \
        --dataname default \
        --mode train \
        --gpu "$GPU" \
        --exp_name "$NAME" \
        $EXTRA_ARGS
}

run_one phase2A_norm_medium  tabdiff_configs_phase2A_normalized_medium.toml
run_one phase2A_norm_gentle  tabdiff_configs_phase2A_normalized_gentle.toml
run_one phase2B_batchcomp    tabdiff_configs_phase2B_batchcomp.toml

echo ""
echo "Phase 2 v2 sweep complete. To evaluate:"
echo "  python scripts/rescore_phase2_class1.py \\"
echo "      --configs phase2A_norm_medium phase2A_norm_gentle phase2B_batchcomp"
