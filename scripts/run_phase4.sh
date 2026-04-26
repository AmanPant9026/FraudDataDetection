#!/usr/bin/env bash
# ==========================================================================
# Phase 4: diversity-aware sampling on the Phase 2 checkpoint.
#
# Two modes (set MODE env var):
#   MODE=sample (default, FAST ~1-5 min): copy Phase 2 checkpoint into
#       a new phase4 directory and re-sample with diversity flags ON.
#       Same trained weights, different sampling procedure.
#   MODE=train (slow ~1.5h): train from scratch under the phase4 name.
#       Useful if you don't have the Phase 2 checkpoint anymore. Since
#       training is unaffected by diversity_sampling flags, the checkpoint
#       will be effectively identical to phase2A_norm_gentle.
# ==========================================================================

set -e

REPO_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
cd "$REPO_ROOT"

GPU=${GPU:-0}
EXTRA_ARGS=${EXTRA_ARGS:-"--no_wandb"}
MODE=${MODE:-sample}

# Activate Phase 4 config
cp tabdiff/configs/tabdiff_configs_phase4.toml tabdiff/configs/tabdiff_configs.toml

case "$MODE" in
    sample)
        echo "============================================================"
        echo "Phase 4 (sample mode): copy Phase 2 ckpt -> sample with diversity"
        echo "============================================================"
        SRC=tabdiff/ckpt/default/phase2A_norm_gentle
        DST=tabdiff/ckpt/default/phase4
        if [ ! -d "$SRC" ]; then
            echo "ERROR: phase2A_norm_gentle checkpoint not found at $SRC"
            echo "Run phase 2 first, or use MODE=train."
            exit 1
        fi
        if [ -d "$DST" ]; then
            echo "Existing phase4 ckpt dir present at $DST; will overwrite."
        fi
        mkdir -p "$DST"
        cp -r "$SRC"/* "$DST"/
        echo "Copied $SRC -> $DST"
        # Now run in test mode to load and sample
        python main.py \
            --dataname default \
            --mode test \
            --gpu "$GPU" \
            --exp_name phase4 \
            $EXTRA_ARGS
        ;;

    train)
        echo "============================================================"
        echo "Phase 4 (train mode): full training from scratch"
        echo "============================================================"
        python main.py \
            --dataname default \
            --mode train \
            --gpu "$GPU" \
            --exp_name phase4 \
            $EXTRA_ARGS
        ;;

    *)
        echo "Unknown MODE: $MODE  (use 'sample' or 'train')"
        exit 1
        ;;
esac

echo ""
echo "Phase 4 done. Evaluate with:"
echo "  python scripts/rescore_phase2_class1.py \\"
echo "      --configs phase4 phase2A_norm_gentle"
