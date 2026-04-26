#!/usr/bin/env bash
# ==========================================================================
# Phase 3 training run: cross-attention decoder + MI-bias encoder
# Built on top of Phase 2A_norm_gentle (the selected Phase 2 winner).
# Single training run, ~1.5h on A6000.
# ==========================================================================

set -e

REPO_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
cd "$REPO_ROOT"

GPU=${GPU:-0}
EXTRA_ARGS=${EXTRA_ARGS:-"--no_wandb"}

echo "============================================================"
echo "Phase 3: cross-attention + MI bias on top of Phase 2 gentle"
echo "============================================================"
cp tabdiff/configs/tabdiff_configs_phase3.toml tabdiff/configs/tabdiff_configs.toml
python main.py \
    --dataname default \
    --mode train \
    --gpu "$GPU" \
    --exp_name phase3 \
    $EXTRA_ARGS

echo ""
echo "Phase 3 training complete. Now evaluate:"
echo "  python scripts/rescore_phase2_class1.py \\"
echo "      --configs phase3 phase2A_norm_gentle"
