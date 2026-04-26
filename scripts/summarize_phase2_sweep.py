"""
scripts/summarize_phase2_sweep.py

Reads the three Phase 2 sweep result directories and prints a side-by-side
comparison of Shape and Trend error rates against the paper baseline.

Run AFTER scripts/run_phase2_sweep.sh has completed all three trainings.
"""

import json
import os
import glob

RESULT_ROOT = "tabdiff/result/default"

RUNS = [
    ('phase2_gentle',     'gentle      alpha=1, beta=1, gamma=0.0'),
    ('phase2_medium',     'medium      alpha=2, beta=2, gamma=0.5'),
    ('phase2_aggressive', 'aggressive  alpha=3, beta=2, gamma=1.0'),
]


def find_latest_metrics(exp_name):
    """
    Each Phase 2 training run writes metric files under
        tabdiff/result/default/<exp_name>/<final_epoch>/[ema/]all_results.json
    Pick the run with the highest epoch number, prefer the EMA variant,
    return its density/Shape and density/Trend values.
    """
    pattern = os.path.join(RESULT_ROOT, exp_name, "*", "ema", "all_results.json")
    candidates = glob.glob(pattern)
    if not candidates:
        pattern = os.path.join(RESULT_ROOT, exp_name, "*", "all_results.json")
        candidates = glob.glob(pattern)
    if not candidates:
        return None

    def epoch_of(path):
        parts = path.replace(RESULT_ROOT + '/', '').split(os.sep)
        try:
            return int(parts[1])
        except (IndexError, ValueError):
            return -1

    latest = max(candidates, key=epoch_of)
    with open(latest) as f:
        data = json.load(f)
    return data, latest


def main():
    print("=" * 80)
    print(f"{'Config':<35} {'Shape err%':>12} {'Trend err%':>12} {'Source':<30}")
    print("=" * 80)

    for exp_name, label in RUNS:
        got = find_latest_metrics(exp_name)
        if got is None:
            print(f"{label:<35} {'--':>12} {'--':>12} (no results yet)")
            continue
        data, path = got
        shape = data.get('density/Shape')
        trend = data.get('density/Trend')
        shape_err = (1 - shape) * 100 if shape is not None else None
        trend_err = (1 - trend) * 100 if trend is not None else None
        short_path = os.sep.join(path.split(os.sep)[-3:])
        shape_str = f"{shape_err:.2f}" if shape_err is not None else '--'
        trend_str = f"{trend_err:.2f}" if trend_err is not None else '--'
        print(f"{label:<35} {shape_str:>12} {trend_str:>12} {short_path:<30}")

    print()
    print("(Lower error % is better. Paper baseline on Default: Shape=1.24, Trend=2.55)")
    print("(Your Phase 1 baseline: Shape=1.24, Trend=1.16)")


if __name__ == '__main__':
    main()
