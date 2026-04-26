"""
scripts/rescore_phase2_class1.py

Class-1-only rescoring for the Phase 2 sweep checkpoints.

This version avoids top-level `import pandas` so it doesn't crash in
environments where pandas's compiled extensions hit libstdc++ issues.
Data I/O is done with stdlib csv + numpy; pandas is only touched via
TabMetrics (which needs it internally to call SDMetrics).  If the
pandas import inside TabMetrics also fails, you'll see a clear error
indicating the env needs to be fixed - but TabMetrics worked during
your training runs, so it should work here too.

What this script does
---------------------
1. Find the label column from data/<dataname>/info.json.
2. Load synthetic/<dataname>/real.csv (csv stdlib), filter to class=1
   rows - call that count K.
3. Write the class-1 subset to a temp CSV so TabMetrics can read it.
4. For each Phase 2 config:
   - Load that config's phase2_*/8000/ema/samples.csv with csv stdlib.
   - Run N_TRIALS random subsamplings, each of K rows from the full
     synthetic set.
   - For each subsample, write to a temp CSV, load with pandas INSIDE
     the TabMetrics flow, compute Shape/Trend against the class-1 real.
5. Report mean +/- std across trials, save a JSON summary.

Usage
-----
    python scripts/rescore_phase2_class1.py
        [--dataname default]
        [--configs phase2_gentle phase2_medium phase2_aggressive]
        [--n_trials 5]
"""

import argparse
import csv
import json
import os
import sys
import tempfile

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

# Note: we do NOT import pandas at top level - that's what was crashing.
# TabMetrics imports pandas itself; if the env is healthy for training,
# that import will succeed when we actually call TabMetrics.
import torch


# =============================================================================
# CSV read/write using stdlib (no pandas)
# =============================================================================

def read_csv_rows(path):
    """
    Read a CSV as (header_list, rows_list_of_lists).  All values kept
    as strings - conversions happen later when needed.
    """
    with open(path, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def write_csv_rows(path, header, rows):
    """Write header + rows back out as a CSV."""
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


# =============================================================================
# Data loading helpers
# =============================================================================

def load_info(dataname):
    """Read <repo>/data/<dataname>/info.json."""
    info_path = os.path.join(REPO_ROOT, 'data', dataname, 'info.json')
    with open(info_path, 'r') as f:
        return json.load(f)


def get_target_column_name(info):
    """
    info['column_names'] is the list of all column names;
    info['target_col_idx'] points at the label.
    """
    col_names = info['column_names']
    target_idx = info['target_col_idx']
    if not target_idx:
        raise ValueError("info.json has no target_col_idx; is this a classification task?")
    return col_names[target_idx[0]]


def filter_rows_by_label(header, rows, label_col, class_value):
    """
    Keep only rows where label_col value equals class_value.  Tries
    int() coercion first, falls back to string comparison so mixed
    CSV cell representations are handled gracefully.
    """
    try:
        label_idx = header.index(label_col)
    except ValueError:
        raise ValueError(f"Label column {label_col!r} not found in CSV header {header}")

    cv = int(class_value)
    out = []
    for row in rows:
        try:
            if int(row[label_idx]) == cv:
                out.append(row)
        except (ValueError, IndexError):
            if str(row[label_idx]) == str(cv):
                out.append(row)
    return out


def count_classes(header, rows, label_col):
    """Return a dict {class_value_str: count}."""
    idx = header.index(label_col)
    counts = {}
    for row in rows:
        v = row[idx]
        counts[v] = counts.get(v, 0) + 1
    return counts


# =============================================================================
# Scoring
# =============================================================================

def score_one_trial(real_class1_csv_path, syn_subsample_csv_path,
                    info, device):
    """
    Use TabMetrics to compute Shape / Trend between a real class-1 CSV
    and one synthetic subsample CSV.  pandas is imported lazily here -
    if it fails we surface a clear error message.
    """
    try:
        import pandas as pd
    except Exception as e:
        raise RuntimeError(
            f"pandas import failed inside score_one_trial: {e}\n"
            "This means your env is broken for pandas. Fix with:\n"
            "  conda install -n $CONDA_DEFAULT_ENV -c conda-forge libstdcxx-ng -y\n"
            "or try:\n"
            "  LD_LIBRARY_PATH=$CONDA_PREFIX/lib python scripts/rescore_phase2_class1.py"
        )

    from tabdiff.metrics import TabMetrics

    metrics = TabMetrics(
        real_data_path=real_class1_csv_path,
        test_data_path=real_class1_csv_path,   # density metric doesn't use test path
        val_data_path=None,
        info=info,
        device=device,
        metric_list=['density'],
    )

    syn_df = pd.read_csv(syn_subsample_csv_path)
    out_metrics, _ = metrics.evaluate(syn_df)
    return {
        'Shape': out_metrics['density/Shape'],
        'Trend': out_metrics['density/Trend'],
        'Overall': out_metrics['density/Overall'],
    }


def rescore_config(exp_name, dataname, info, device, target_col,
                   real_class1_csv_path, n_real_class1, n_trials,
                   base_seed, tmp_dir):
    """
    Run n_trials random-subsample scorings for one Phase 2 config.
    Returns aggregated statistics, or None if samples.csv is missing.
    """
    syn_csv = os.path.join(
        REPO_ROOT, 'tabdiff', 'result', dataname, exp_name,
        '8000', 'ema', 'samples.csv',
    )
    if not os.path.exists(syn_csv):
        print(f"[{exp_name}] MISSING: {syn_csv}")
        return None

    print(f"\n[{exp_name}] loading {syn_csv}")
    syn_header, syn_rows = read_csv_rows(syn_csv)
    print(f"[{exp_name}] synthetic rows: {len(syn_rows)}")

    syn_class_dist = count_classes(syn_header, syn_rows, target_col)
    print(f"[{exp_name}] synthetic class distribution: {syn_class_dist}")

    # Defensive: if synthetic somehow isn't all class-1, filter down.
    if len(syn_class_dist) > 1 or '1' not in syn_class_dist:
        print(f"[{exp_name}] filtering to class=1 only...")
        syn_rows = filter_rows_by_label(syn_header, syn_rows, target_col, 1)
        print(f"[{exp_name}] synthetic class=1 rows after filter: {len(syn_rows)}")

    if len(syn_rows) == 0:
        print(f"[{exp_name}] no class-1 rows available; skipping.")
        return None

    replace = len(syn_rows) < n_real_class1
    if replace:
        print(f"[{exp_name}] WARNING: only {len(syn_rows)} synthetic rows available, "
              f"less than {n_real_class1} needed; subsampling WITH replacement.")

    n_syn = len(syn_rows)
    # np.array with dtype=object keeps the string cells intact (no type inference).
    syn_rows_np = np.array(syn_rows, dtype=object)

    shapes, trends, overalls = [], [], []
    for t in range(n_trials):
        rng = np.random.RandomState(base_seed + t)
        idx = rng.choice(n_syn, size=n_real_class1, replace=replace)
        subsample_rows = [syn_rows_np[i].tolist() for i in idx]

        subsample_csv = os.path.join(tmp_dir, f'{exp_name}_trial{t}.csv')
        write_csv_rows(subsample_csv, syn_header, subsample_rows)

        m = score_one_trial(real_class1_csv_path, subsample_csv, info, device)

        shape_err = (1 - m['Shape']) * 100
        trend_err = (1 - m['Trend']) * 100
        print(f"  trial {t+1}/{n_trials}: Shape={m['Shape']:.4f} "
              f"(err {shape_err:.2f}%)  Trend={m['Trend']:.4f} "
              f"(err {trend_err:.2f}%)")

        shapes.append(m['Shape'])
        trends.append(m['Trend'])
        overalls.append(m['Overall'])

        try:
            os.remove(subsample_csv)
        except OSError:
            pass

    shapes = np.array(shapes)
    trends = np.array(trends)
    overalls = np.array(overalls)

    return {
        'exp_name': exp_name,
        'n_trials': n_trials,
        'n_rows_per_trial': n_real_class1,
        'Shape_mean': float(shapes.mean()),
        'Shape_std': float(shapes.std(ddof=1)) if n_trials > 1 else 0.0,
        'Trend_mean': float(trends.mean()),
        'Trend_std': float(trends.std(ddof=1)) if n_trials > 1 else 0.0,
        'Overall_mean': float(overalls.mean()),
        'Overall_std': float(overalls.std(ddof=1)) if n_trials > 1 else 0.0,
        'Shape_err_pct_mean': float((1 - shapes.mean()) * 100),
        'Trend_err_pct_mean': float((1 - trends.mean()) * 100),
        'Shape_err_pct_std': float(shapes.std(ddof=1) * 100) if n_trials > 1 else 0.0,
        'Trend_err_pct_std': float(trends.std(ddof=1) * 100) if n_trials > 1 else 0.0,
    }


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Class-1-only rescore for Phase 2 sweep.",
    )
    parser.add_argument('--dataname', type=str, default='default')
    parser.add_argument('--configs', nargs='+', default=[
        'phase2_gentle', 'phase2_medium', 'phase2_aggressive',
    ])
    parser.add_argument('--n_trials', type=int, default=5)
    parser.add_argument('--base_seed', type=int, default=42)
    parser.add_argument('--gpu', type=int, default=-1,
                        help="GPU index for TabMetrics; density is CPU so -1 is fine.")
    args = parser.parse_args()

    device = (torch.device(f'cuda:{args.gpu}')
              if args.gpu >= 0 and torch.cuda.is_available()
              else torch.device('cpu'))

    # -------- Load data info and target column -----------------------
    info = load_info(args.dataname)
    target_col = get_target_column_name(info)
    print(f"Target column: {target_col!r}")

    # -------- Load and filter the real reference data ----------------
    real_csv = os.path.join(REPO_ROOT, 'synthetic', args.dataname, 'real.csv')
    if not os.path.exists(real_csv):
        print(f"ERROR: real CSV not found at {real_csv}")
        sys.exit(1)
    print(f"Loading real reference: {real_csv}")
    real_header, real_rows = read_csv_rows(real_csv)
    real_class_dist = count_classes(real_header, real_rows, target_col)
    print(f"Real total rows: {len(real_rows)}  class distribution: {real_class_dist}")

    real_class1_rows = filter_rows_by_label(real_header, real_rows, target_col, 1)
    n_real_class1 = len(real_class1_rows)
    print(f"Real class=1 rows: {n_real_class1}")

    if n_real_class1 == 0:
        print("ERROR: no real class-1 rows found; cannot rescore.")
        sys.exit(1)

    # Write filtered real CSV to a temp file (TabMetrics reads from disk).
    tmp_dir = tempfile.mkdtemp(prefix='tabdiff_rescore_')
    real_class1_csv_path = os.path.join(tmp_dir, 'real_class1.csv')
    write_csv_rows(real_class1_csv_path, real_header, real_class1_rows)
    print(f"Wrote real class-1 subset to: {real_class1_csv_path}")

    # -------- Run rescoring for each config --------------------------
    results = []
    for cfg in args.configs:
        try:
            r = rescore_config(
                exp_name=cfg,
                dataname=args.dataname,
                info=info,
                device=device,
                target_col=target_col,
                real_class1_csv_path=real_class1_csv_path,
                n_real_class1=n_real_class1,
                n_trials=args.n_trials,
                base_seed=args.base_seed,
                tmp_dir=tmp_dir,
            )
            if r is not None:
                results.append(r)
        except Exception as e:
            print(f"[{cfg}] FAILED: {e}")
            import traceback; traceback.print_exc()

    # -------- Save results JSON --------------------------------------
    out_json = os.path.join(
        REPO_ROOT, 'tabdiff', 'result', args.dataname,
        'phase2_class1_rescore_summary.json',
    )
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump({'n_real_class1': n_real_class1, 'results': results},
                  f, indent=2)
    print(f"\nSummary written to: {out_json}")

    # -------- Final comparison table ---------------------------------
    print("\n" + "=" * 92)
    print("CLASS-1 ONLY RESCORE RESULTS")
    print(f"({args.n_trials} subsample trials per config, "
          f"{n_real_class1} rows per trial)")
    print("=" * 92)
    print(f"{'Config':<30} {'Shape err %':>20} {'Trend err %':>20} {'Overall':>15}")
    print("-" * 92)
    print(f"{'(Phase 1 baseline, full real)':<30} {'1.24':>20} {'1.16':>20} {'-':>15}")
    print(f"{'(Paper baseline, full real)':<30} {'1.24':>20} {'2.55':>20} {'-':>15}")
    print("-" * 92)
    for r in results:
        shape_str = f"{r['Shape_err_pct_mean']:.2f} \u00b1 {r['Shape_err_pct_std']:.2f}"
        trend_str = f"{r['Trend_err_pct_mean']:.2f} \u00b1 {r['Trend_err_pct_std']:.2f}"
        overall_str = f"{r['Overall_mean']:.4f}"
        print(f"{r['exp_name']:<30} {shape_str:>20} {trend_str:>20} {overall_str:>15}")

    print()
    print("Interpretation:")
    print(f"  Lower error % is better. Mean \u00b1 std across {args.n_trials} "
          "random subsamples.")
    print("  These numbers use class-1-only on both sides \u2014 apples to apples.")
    print("  Phase 1 baseline used the FULL real distribution so it's not")
    print("  strictly comparable; the meaningful comparison is between the")
    print("  three Phase 2 configs above.")


if __name__ == '__main__':
    main()
