#!/usr/bin/env bash
# ==========================================================================
# Phase 5 - Fraud-detection downstream evaluation
# Three augmentation methods (no-aug, SMOTE, TabDiff-Aug) compared on
# three classifiers (XGBoost, Logistic Regression, FCNN), three seeds,
# three ratios. ~63 training runs, ~2 hours on a machine with GPU.
# ==========================================================================

set -e

REPO_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
cd "$REPO_ROOT"

# Defaults (override with env vars)
GPU=${GPU:-0}
SYNTHETIC_CSV=${SYNTHETIC_CSV:-tabdiff/result/default/phase4/8000/ema/samples.csv}
REAL_TRAIN=${REAL_TRAIN:-synthetic/default/real.csv}
REAL_TEST=${REAL_TEST:-synthetic/default/test.csv}

echo "============================================================"
echo "Phase 5 fraud-detection evaluation"
echo "============================================================"
echo "  Synthetic source: $SYNTHETIC_CSV"
echo "  Real train      : $REAL_TRAIN"
echo "  Real test       : $REAL_TEST"
echo "  GPU             : $GPU"
echo

# Verify dependencies
python -c "
missing = []
try:
    import xgboost
except ImportError:
    missing.append('xgboost')
try:
    import imblearn
except ImportError:
    missing.append('imbalanced-learn')
try:
    import sklearn
except ImportError:
    missing.append('scikit-learn')
if missing:
    print('ERROR: Missing dependencies: ' + ', '.join(missing))
    print('Install with: pip install ' + ' '.join(missing))
    import sys; sys.exit(1)
print('All Phase 5 dependencies available.')
"

# Verify input files exist
for f in "$SYNTHETIC_CSV" "$REAL_TRAIN" "$REAL_TEST"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: file not found: $f"
        exit 1
    fi
done

# Run the evaluation
python scripts/phase5_eval.py \
    --synthetic_csv "$SYNTHETIC_CSV" \
    --real_train_csv "$REAL_TRAIN" \
    --real_test_csv "$REAL_TEST" \
    --ratios 1 2 5 \
    --seeds 42 43 44 \
    --classifiers xgboost lr fcnn \
    --methods no_aug smote tabdiff \
    --gpu "$GPU" \
    --out_json tabdiff/result/default/phase5_results.json

echo
echo "Phase 5 complete. Results JSON:"
echo "  tabdiff/result/default/phase5_results.json"
echo
echo "Comparison table printed above. Copy into PHASE_5_REPORT.md."
