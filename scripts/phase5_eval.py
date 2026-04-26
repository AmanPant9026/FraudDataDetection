# """
# scripts/phase5_eval.py

# Phase 5 - Downstream fraud-detection evaluation.

# Headline experiment: train classifiers on (real Default training data)
# optionally augmented with synthetic class-1 (defaulter) samples, evaluate
# on the (real-only) held-out test set. Compare three strategies:

#   - No augmentation: just train on real data
#   - SMOTE: classical interpolation-based oversampling
#   - TabDiff-Aug: our pipeline (Phase 1 + Phase 2 gentle + Phase 4)

# For each method, sweep three augmentation ratios (1x, 2x, 5x of the
# real defaulter count). 0x is implicit in the No-augmentation cell.

# Three classifiers: XGBoost, Logistic Regression, FCNN.
# Three random seeds per cell for std bars.

# Metrics (computed on the real test set):
#   - PR-AUC (precision-recall area under curve, the standard for imbalanced)
#   - F1 at the F1-maximising threshold
#   - Recall at 90% precision

# Outputs:
#   - tabdiff/result/default/phase5_results.json
#   - Printed comparison table

# Usage
# -----
#     python scripts/phase5_eval.py
#         [--synthetic_csv tabdiff/result/default/phase4/8000/ema/samples.csv]
#         [--real_train_csv synthetic/default/real.csv]
#         [--real_test_csv synthetic/default/test.csv]
#         [--ratios 1 2 5]
#         [--seeds 42 43 44]
#         [--classifiers xgboost lr fcnn]
#         [--methods no_aug smote tabdiff]

# Dependencies
# ------------
#     pip install xgboost imbalanced-learn scikit-learn numpy
# """

# import argparse
# import csv
# import json
# import os
# import sys
# import time
# import warnings

# import numpy as np
# import torch
# import torch.nn as nn

# warnings.filterwarnings('ignore')


# # =============================================================================
# # CSV I/O - pandas-free
# # =============================================================================

# def read_csv_typed(path):
#     """
#     Read CSV into (header, X, y). Assumes label is the last column.
#     Returns float32 X (N, n_features) and int64 y (N,).
#     """
#     with open(path, newline='') as f:
#         reader = csv.reader(f)
#         header = next(reader)
#         rows = list(reader)
#     n = len(rows)
#     n_cols = len(header)
#     X = np.zeros((n, n_cols - 1), dtype=np.float32)
#     y = np.zeros(n, dtype=np.int64)
#     for i, row in enumerate(rows):
#         for j in range(n_cols - 1):
#             try:
#                 X[i, j] = float(row[j])
#             except (ValueError, IndexError):
#                 X[i, j] = 0.0
#         try:
#             y[i] = int(float(row[-1]))
#         except (ValueError, IndexError):
#             y[i] = 0
#     return header, X, y


# def detect_categorical_cols(X, header, threshold=20):
#     """
#     Heuristic: a column is categorical if all observed values are integers
#     (within float tolerance) AND it has <= threshold unique values.
#     On Default this catches SEX, EDUCATION, MARRIAGE, PAY_0..PAY_6;
#     leaves LIMIT_BAL, AGE, BILL_AMT*, PAY_AMT* as numerical.
#     """
#     cat_idx = []
#     for j in range(X.shape[1]):
#         col = X[:, j]
#         if not np.allclose(col, np.round(col), atol=1e-6):
#             continue
#         if len(np.unique(col)) <= threshold:
#             cat_idx.append(j)
#     return cat_idx


# # =============================================================================
# # Augmentation strategies
# # =============================================================================

# def augment_no_aug(X_real, y_real, **kwargs):
#     return X_real, y_real


# def augment_smote(X_real, y_real, target_n_class1, seed, **kwargs):
#     """
#     Run SMOTE to bring class-1 count up to target_n_class1.
#     """
#     try:
#         from imblearn.over_sampling import SMOTE
#     except ImportError:
#         raise ImportError(
#             "SMOTE requires imbalanced-learn. Install with:\n"
#             "  pip install imbalanced-learn"
#         )
#     n_class0 = int((y_real == 0).sum())
#     sampling_strategy = {0: n_class0, 1: int(target_n_class1)}
#     sm = SMOTE(sampling_strategy=sampling_strategy, random_state=seed)
#     X_aug, y_aug = sm.fit_resample(X_real, y_real)
#     return X_aug, y_aug


# def augment_tabdiff(X_real, y_real, X_synth_class1, n_extra_class1, seed, **kwargs):
#     """
#     Concatenate `n_extra_class1` random rows from synthetic defaulters
#     onto the real training set.
#     """
#     rng = np.random.RandomState(seed)
#     n_avail = X_synth_class1.shape[0]
#     if n_extra_class1 > n_avail:
#         idx = rng.choice(n_avail, size=n_extra_class1, replace=True)
#     else:
#         idx = rng.choice(n_avail, size=n_extra_class1, replace=False)
#     X_extra = X_synth_class1[idx]
#     y_extra = np.ones(n_extra_class1, dtype=y_real.dtype)
#     X_aug = np.vstack([X_real, X_extra])
#     y_aug = np.concatenate([y_real, y_extra])
#     perm = rng.permutation(len(y_aug))
#     return X_aug[perm], y_aug[perm]


# # =============================================================================
# # Classifiers
# # =============================================================================

# def train_xgboost(X_train, y_train, seed):
#     try:
#         import xgboost as xgb
#     except ImportError:
#         raise ImportError("XGBoost required: pip install xgboost")
#     model = xgb.XGBClassifier(
#         n_estimators=300, max_depth=6, learning_rate=0.1,
#         objective='binary:logistic', eval_metric='aucpr',
#         random_state=seed, n_jobs=-1, tree_method='hist', verbosity=0,
#     )
#     model.fit(X_train, y_train)
#     return None, model


# def predict_xgboost(model, X):
#     return model.predict_proba(X)[:, 1]


# def train_lr(X_train, y_train, seed, cat_indices):
#     from sklearn.linear_model import LogisticRegression
#     from sklearn.preprocessing import StandardScaler, OneHotEncoder
#     from sklearn.compose import ColumnTransformer

#     n_features = X_train.shape[1]
#     num_indices = [i for i in range(n_features) if i not in cat_indices]
#     # MEMORY FIX: use sparse_output=True for one-hot. With 56k+ rows
#     # and 30+ one-hot columns, dense matrices balloon memory; sparse
#     # cuts it ~10x. Compatible with sklearn's LR `liblinear` solver.
#     pre = ColumnTransformer([
#         ('num', StandardScaler(), num_indices),
#         ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True), cat_indices),
#     ], sparse_threshold=0.3)   # output will be sparse if >30% sparse
#     X_train_t = pre.fit_transform(X_train)
#     # MEMORY FIX: liblinear is single-threaded but uses far less memory
#     # than lbfgs on wide one-hot data. For binary classification on
#     # ~50-60k rows it converges in seconds, well under lbfgs's RAM use.
#     model = LogisticRegression(max_iter=2000, C=1.0, random_state=seed,
#                                solver='liblinear')
#     model.fit(X_train_t, y_train)
#     return None, (pre, model)


# def predict_lr(model_tup, X):
#     pre, model = model_tup
#     return model.predict_proba(pre.transform(X))[:, 1]


# class FCNN(nn.Module):
#     def __init__(self, d_in, hidden=128, dropout=0.3):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
#             nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
#             nn.Linear(hidden, 1),
#         )

#     def forward(self, x):
#         return self.net(x).squeeze(-1)


# def train_fcnn(X_train, y_train, seed, cat_indices, device,
#                epochs=50, batch_size=512, lr=1e-3, val_frac=0.15):
#     from sklearn.preprocessing import StandardScaler, OneHotEncoder
#     from sklearn.compose import ColumnTransformer
#     from sklearn.metrics import average_precision_score

#     n_features = X_train.shape[1]
#     num_indices = [i for i in range(n_features) if i not in cat_indices]
#     pre = ColumnTransformer([
#         ('num', StandardScaler(), num_indices),
#         ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_indices),
#     ])
#     X_t = pre.fit_transform(X_train).astype(np.float32)
#     y_t = y_train.astype(np.int64)

#     rng = np.random.RandomState(seed)
#     n = X_t.shape[0]
#     idx = rng.permutation(n)
#     n_val = int(n * val_frac)
#     val_idx, tr_idx = idx[:n_val], idx[n_val:]

#     X_tr = torch.as_tensor(X_t[tr_idx], device=device)
#     y_tr = torch.as_tensor(y_t[tr_idx], dtype=torch.float32, device=device)
#     X_val = torch.as_tensor(X_t[val_idx], device=device)
#     y_val_np = y_t[val_idx]

#     torch.manual_seed(seed)
#     model = FCNN(d_in=X_t.shape[1]).to(device)
#     opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
#     pos_weight = torch.tensor(
#         [(y_tr == 0).float().sum() / max(1.0, (y_tr == 1).float().sum())],
#         device=device,
#     )
#     loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

#     best_aucpr, best_state, bad = -1.0, None, 0
#     patience = 5
#     for _ in range(epochs):
#         model.train()
#         perm = torch.randperm(X_tr.shape[0], device=device)
#         for s in range(0, X_tr.shape[0], batch_size):
#             b = perm[s:s + batch_size]
#             opt.zero_grad()
#             loss = loss_fn(model(X_tr[b]), y_tr[b])
#             loss.backward()
#             opt.step()
#         model.eval()
#         with torch.no_grad():
#             val_logits = model(X_val).cpu().numpy()
#         val_probs = 1.0 / (1.0 + np.exp(-val_logits))
#         v_aucpr = average_precision_score(y_val_np, val_probs)
#         if v_aucpr > best_aucpr:
#             best_aucpr = v_aucpr
#             best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
#             bad = 0
#         else:
#             bad += 1
#             if bad >= patience:
#                 break

#     model.load_state_dict(best_state)
#     model.eval()
#     return None, (pre, model, device)


# def predict_fcnn(model_tup, X):
#     pre, model, device = model_tup
#     X_t = pre.transform(X).astype(np.float32)
#     with torch.no_grad():
#         logits = model(torch.as_tensor(X_t, device=device)).cpu().numpy()
#     return 1.0 / (1.0 + np.exp(-logits))


# CLASSIFIER_REGISTRY = {
#     'xgboost': (train_xgboost, predict_xgboost),
#     'lr':      (train_lr,      predict_lr),
#     'fcnn':    (train_fcnn,    predict_fcnn),
# }


# # =============================================================================
# # Metrics
# # =============================================================================

# def compute_metrics(y_true, y_pred_proba):
#     from sklearn.metrics import average_precision_score, precision_recall_curve

#     pr_auc = average_precision_score(y_true, y_pred_proba)

#     precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
#     f1_vals = 2 * (precision * recall) / np.maximum(precision + recall, 1e-12)
#     f1_vals = np.nan_to_num(f1_vals, nan=0.0)
#     # exclude the +inf-threshold endpoint where precision=1, recall=0
#     f1_best = float(f1_vals[:-1].max()) if len(f1_vals) > 1 else float(f1_vals.max())

#     mask = precision >= 0.9
#     recall_at_90p = float(recall[mask].max()) if mask.sum() else 0.0

#     return {
#         'pr_auc': float(pr_auc),
#         'f1_best': f1_best,
#         'recall_at_90p_precision': recall_at_90p,
#     }


# # =============================================================================
# # Per-cell runner
# # =============================================================================

# def run_one_cell(X_real_train, y_real_train, X_test, y_test,
#                  X_synth_class1, n_extra_class1, augmenter_name,
#                  classifier_name, cat_indices, seed, device):
#     if augmenter_name == 'no_aug':
#         X_train, y_train = augment_no_aug(X_real_train, y_real_train)
#     elif augmenter_name == 'smote':
#         n_target = int((y_real_train == 1).sum() + n_extra_class1)
#         X_train, y_train = augment_smote(
#             X_real_train, y_real_train, target_n_class1=n_target, seed=seed,
#         )
#     elif augmenter_name == 'tabdiff':
#         X_train, y_train = augment_tabdiff(
#             X_real_train, y_real_train, X_synth_class1,
#             n_extra_class1=n_extra_class1, seed=seed,
#         )
#     else:
#         raise ValueError(f"Unknown augmenter: {augmenter_name}")

#     train_fn, pred_fn = CLASSIFIER_REGISTRY[classifier_name]
#     if classifier_name == 'fcnn':
#         _, model = train_fn(X_train, y_train, seed=seed,
#                             cat_indices=cat_indices, device=device)
#     elif classifier_name == 'lr':
#         _, model = train_fn(X_train, y_train, seed=seed,
#                             cat_indices=cat_indices)
#     else:
#         _, model = train_fn(X_train, y_train, seed=seed)

#     y_pred = pred_fn(model, X_test)
#     metrics = compute_metrics(y_test, y_pred)
#     metrics['n_train'] = int(len(y_train))
#     metrics['n_class1_train'] = int((y_train == 1).sum())
#     return metrics


# # =============================================================================
# # Main + comparison table
# # =============================================================================

# def print_comparison_table(results, args):
#     from collections import defaultdict
#     grouped = defaultdict(list)
#     for r in results:
#         grouped[(r['method'], r['ratio'], r['classifier'])].append(r)

#     print()
#     print("=" * 100)
#     print("PHASE 5 RESULTS (mean +/- std across seeds)")
#     print("=" * 100)
#     print(f"{'Method':<10} {'Ratio':<7} {'Classifier':<10} "
#           f"{'PR-AUC':<16} {'F1*':<16} {'R@90P':<16}")
#     print("-" * 100)
#     method_order = ['no_aug', 'smote', 'tabdiff']
#     for method in method_order:
#         if method not in args.methods:
#             continue
#         ratios = [0.0] if method == 'no_aug' else args.ratios
#         for ratio in ratios:
#             for clf in args.classifiers:
#                 key = (method, ratio, clf)
#                 if key not in grouped:
#                     continue
#                 cells = grouped[key]
#                 pr = np.array([c['pr_auc'] for c in cells])
#                 f1 = np.array([c['f1_best'] for c in cells])
#                 r90 = np.array([c['recall_at_90p_precision'] for c in cells])
#                 std_pr = pr.std(ddof=1) if len(pr) > 1 else 0.0
#                 std_f1 = f1.std(ddof=1) if len(f1) > 1 else 0.0
#                 std_r90 = r90.std(ddof=1) if len(r90) > 1 else 0.0
#                 pr_str = f"{pr.mean():.4f} \u00b1 {std_pr:.4f}"
#                 f1_str = f"{f1.mean():.4f} \u00b1 {std_f1:.4f}"
#                 r90_str = f"{r90.mean():.4f} \u00b1 {std_r90:.4f}"
#                 ratio_str = "-" if method == 'no_aug' else f"{ratio:g}x"
#                 print(f"{method:<10} {ratio_str:<7} {clf:<10} "
#                       f"{pr_str:<16} {f1_str:<16} {r90_str:<16}")
#     print("=" * 100)
#     print("\nReading guide:")
#     print("  PR-AUC  : higher is better (standard imbalanced-classification metric)")
#     print("  F1*     : F1 at the threshold that maximises F1; higher is better")
#     print("  R@90P   : recall at 90% precision; higher is better")
#     print("\nCompare augmentation methods at the same (ratio, classifier) row.")


# def main():
#     parser = argparse.ArgumentParser(
#         description="Phase 5 fraud-detection evaluation."
#     )
#     parser.add_argument('--synthetic_csv', type=str,
#                         default='tabdiff/result/default/phase4/8000/ema/samples.csv')
#     parser.add_argument('--real_train_csv', type=str,
#                         default='synthetic/default/real.csv')
#     parser.add_argument('--real_test_csv', type=str,
#                         default='synthetic/default/test.csv')
#     parser.add_argument('--ratios', type=float, nargs='+', default=[1.0, 2.0, 5.0])
#     parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
#     parser.add_argument('--classifiers', type=str, nargs='+',
#                         default=['xgboost', 'lr', 'fcnn'],
#                         choices=['xgboost', 'lr', 'fcnn'])
#     parser.add_argument('--methods', type=str, nargs='+',
#                         default=['no_aug', 'smote', 'tabdiff'],
#                         choices=['no_aug', 'smote', 'tabdiff'])
#     parser.add_argument('--gpu', type=int, default=0,
#                         help='GPU index for FCNN. -1 for CPU.')
#     parser.add_argument('--out_json', type=str,
#                         default='tabdiff/result/default/phase5_results.json')
#     args = parser.parse_args()

#     device = torch.device(f'cuda:{args.gpu}') if (args.gpu >= 0 and torch.cuda.is_available()) else torch.device('cpu')
#     print(f"Device for FCNN: {device}")

#     print(f"\nLoading real train: {args.real_train_csv}")
#     header_train, X_real_train, y_real_train = read_csv_typed(args.real_train_csv)
#     print(f"  {X_real_train.shape}  class dist: 0={int((y_real_train==0).sum())} 1={int((y_real_train==1).sum())}")

#     print(f"Loading real test: {args.real_test_csv}")
#     header_test, X_test, y_test = read_csv_typed(args.real_test_csv)
#     print(f"  {X_test.shape}  class dist: 0={int((y_test==0).sum())} 1={int((y_test==1).sum())}")

#     if 'tabdiff' in args.methods:
#         print(f"Loading synthetic: {args.synthetic_csv}")
#         header_synth, X_synth, y_synth = read_csv_typed(args.synthetic_csv)
#         mask = y_synth == 1
#         X_synth_class1 = X_synth[mask]
#         print(f"  {X_synth.shape}, after class=1 filter: {X_synth_class1.shape}")
#     else:
#         X_synth_class1 = None

#     cat_indices = detect_categorical_cols(X_real_train, header_train)
#     print(f"Detected categorical column indices: {cat_indices}")
#     print(f"  (column names: {[header_train[i] for i in cat_indices]})")

#     n_real_class1 = int((y_real_train == 1).sum())
#     print(f"\nReal class-1 count: {n_real_class1}")
#     for r in args.ratios:
#         print(f"   {r}x => add {int(n_real_class1 * r)} synthetic defaulters")

#     # Calculate total cells for progress display
#     total_cells = 0
#     for m in args.methods:
#         ratio_count = 1 if m == 'no_aug' else len(args.ratios)
#         total_cells += ratio_count * len(args.classifiers) * len(args.seeds)
#     print(f"\nTotal cells: {total_cells}")
#     print("=" * 80)

#     # ---------- INCREMENTAL CHECKPOINTING ----------
#     # If --out_json already exists from a partial prior run, load the
#     # results that completed, and skip cells that have already been
#     # successfully evaluated. Lets us resume from a kill/OOM crash.
#     completed_keys = set()
#     results = []
#     if os.path.exists(args.out_json):
#         try:
#             with open(args.out_json, 'r') as f:
#                 prev = json.load(f)
#             for r in prev.get('results', []):
#                 # Only treat finished cells (no NaN PR-AUC) as completed.
#                 if not (isinstance(r.get('pr_auc'), float) and np.isnan(r['pr_auc'])):
#                     key = (r['method'], r['ratio'], r['classifier'], r['seed'])
#                     completed_keys.add(key)
#                     results.append(r)
#             print(f"\n[resume] Loaded {len(completed_keys)} previously completed cells "
#                   f"from {args.out_json}; will skip those.")
#         except Exception as e:
#             print(f"[resume] Could not parse existing {args.out_json} ({e}); "
#                   "starting fresh.")
#             completed_keys = set()
#             results = []

#     # Save the partial results JSON immediately so we have a baseline file
#     # to overwrite. Subsequent saves happen after every cell.
#     def _save_partial():
#         os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
#         with open(args.out_json, 'w') as f:
#             json.dump({
#                 'config': {
#                     'synthetic_csv': args.synthetic_csv,
#                     'real_train_csv': args.real_train_csv,
#                     'real_test_csv': args.real_test_csv,
#                     'ratios': args.ratios,
#                     'seeds': args.seeds,
#                     'classifiers': args.classifiers,
#                     'methods': args.methods,
#                 },
#                 'n_real_class1': n_real_class1,
#                 'results': results,
#             }, f, indent=2)

#     _save_partial()

#     cell_idx = 0
#     t0 = time.time()
#     for method in args.methods:
#         ratios_for_method = [0.0] if method == 'no_aug' else args.ratios
#         for ratio in ratios_for_method:
#             n_extra = int(n_real_class1 * ratio)
#             for clf in args.classifiers:
#                 for seed in args.seeds:
#                     cell_idx += 1
#                     key = (method, ratio, clf, seed)
#                     if key in completed_keys:
#                         print(f"\n[{cell_idx}/{total_cells}] method={method:>8}  "
#                               f"ratio={ratio:>3}x  clf={clf:<8} seed={seed}  [SKIP - already done]")
#                         continue
#                     cell_t = time.time()
#                     print(f"\n[{cell_idx}/{total_cells}] method={method:>8}  "
#                           f"ratio={ratio:>3}x  clf={clf:<8} seed={seed}")
#                     try:
#                         m = run_one_cell(
#                             X_real_train, y_real_train, X_test, y_test,
#                             X_synth_class1, n_extra,
#                             augmenter_name=method,
#                             classifier_name=clf,
#                             cat_indices=cat_indices,
#                             seed=seed,
#                             device=device,
#                         )
#                     except Exception as e:
#                         print(f"  FAILED: {e}")
#                         import traceback; traceback.print_exc()
#                         m = {
#                             'pr_auc': float('nan'), 'f1_best': float('nan'),
#                             'recall_at_90p_precision': float('nan'),
#                             'n_train': -1, 'n_class1_train': -1, 'error': str(e),
#                         }
#                     elapsed = time.time() - cell_t
#                     print(f"  PR-AUC={m['pr_auc']:.4f}  F1*={m['f1_best']:.4f}  "
#                           f"R@90P={m['recall_at_90p_precision']:.4f}  "
#                           f"({elapsed:.1f}s, n_train={m.get('n_train', '?')})")
#                     results.append({
#                         'method': method, 'ratio': ratio,
#                         'classifier': clf, 'seed': seed, **m,
#                     })
#                     # INCREMENTAL CHECKPOINT: save after every cell.
#                     # If the process is killed, we lose at most one cell.
#                     _save_partial()

#     print(f"\nAll cells done in {(time.time()-t0)/60:.1f} min")

#     # Final save (incremental saves already happened after each cell;
#     # this is a no-op confirmation but keeps the same file).
#     _save_partial()
#     print(f"\nResults JSON saved: {args.out_json}")

#     print_comparison_table(results, args)


# if __name__ == '__main__':
#     main()

"""
scripts/phase5_eval.py

Phase 5 - Downstream fraud-detection evaluation.

Headline experiment: train classifiers on (real Default training data)
optionally augmented with synthetic class-1 (defaulter) samples, evaluate
on the (real-only) held-out test set. Compare three strategies:

  - No augmentation: just train on real data
  - SMOTE: classical interpolation-based oversampling
  - TabDiff-Aug: our pipeline (Phase 1 + Phase 2 gentle + Phase 4)

For each method, sweep three augmentation ratios (1x, 2x, 5x of the
real defaulter count). 0x is implicit in the No-augmentation cell.

Three classifiers: XGBoost, Logistic Regression, FCNN.
Three random seeds per cell for std bars.

Metrics (computed on the real test set):
  - PR-AUC (precision-recall area under curve, the standard for imbalanced)
  - F1 at threshold 0.5 (standard binary-classifier convention)
  - Recall at 90% precision

Outputs:
  - tabdiff/result/default/phase5_results.json
  - Printed comparison table

Usage
-----
    python scripts/phase5_eval.py
        [--synthetic_csv tabdiff/result/default/phase4/8000/ema/samples.csv]
        [--real_train_csv synthetic/default/real.csv]
        [--real_test_csv synthetic/default/test.csv]
        [--ratios 1 2 5]
        [--seeds 42 43 44]
        [--classifiers xgboost lr fcnn]
        [--methods no_aug smote tabdiff]

Dependencies
------------
    pip install xgboost imbalanced-learn scikit-learn numpy
"""

import argparse
import csv
import json
import os
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings('ignore')


# =============================================================================
# CSV I/O - pandas-free
# =============================================================================

def read_csv_typed(path):
    """
    Read CSV into (header, X, y). Assumes label is the last column.
    Returns float32 X (N, n_features) and int64 y (N,).
    """
    with open(path, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    n = len(rows)
    n_cols = len(header)
    X = np.zeros((n, n_cols - 1), dtype=np.float32)
    y = np.zeros(n, dtype=np.int64)
    for i, row in enumerate(rows):
        for j in range(n_cols - 1):
            try:
                X[i, j] = float(row[j])
            except (ValueError, IndexError):
                X[i, j] = 0.0
        try:
            y[i] = int(float(row[-1]))
        except (ValueError, IndexError):
            y[i] = 0
    return header, X, y


def detect_categorical_cols(X, header, threshold=20):
    """
    Heuristic: a column is categorical if all observed values are integers
    (within float tolerance) AND it has <= threshold unique values.
    On Default this catches SEX, EDUCATION, MARRIAGE, PAY_0..PAY_6;
    leaves LIMIT_BAL, AGE, BILL_AMT*, PAY_AMT* as numerical.
    """
    cat_idx = []
    for j in range(X.shape[1]):
        col = X[:, j]
        if not np.allclose(col, np.round(col), atol=1e-6):
            continue
        if len(np.unique(col)) <= threshold:
            cat_idx.append(j)
    return cat_idx


# =============================================================================
# Augmentation strategies
# =============================================================================

def augment_no_aug(X_real, y_real, **kwargs):
    return X_real, y_real


def augment_smote(X_real, y_real, target_n_class1, seed, **kwargs):
    """
    Run SMOTE to bring class-1 count up to target_n_class1.
    """
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        raise ImportError(
            "SMOTE requires imbalanced-learn. Install with:\n"
            "  pip install imbalanced-learn"
        )
    n_class0 = int((y_real == 0).sum())
    sampling_strategy = {0: n_class0, 1: int(target_n_class1)}
    sm = SMOTE(sampling_strategy=sampling_strategy, random_state=seed)
    X_aug, y_aug = sm.fit_resample(X_real, y_real)
    return X_aug, y_aug


def augment_tabdiff(X_real, y_real, X_synth_class1, n_extra_class1, seed, **kwargs):
    """
    Concatenate `n_extra_class1` random rows from synthetic defaulters
    onto the real training set.
    """
    rng = np.random.RandomState(seed)
    n_avail = X_synth_class1.shape[0]
    if n_extra_class1 > n_avail:
        idx = rng.choice(n_avail, size=n_extra_class1, replace=True)
    else:
        idx = rng.choice(n_avail, size=n_extra_class1, replace=False)
    X_extra = X_synth_class1[idx]
    y_extra = np.ones(n_extra_class1, dtype=y_real.dtype)
    X_aug = np.vstack([X_real, X_extra])
    y_aug = np.concatenate([y_real, y_extra])
    perm = rng.permutation(len(y_aug))
    return X_aug[perm], y_aug[perm]


# =============================================================================
# Classifiers
# =============================================================================

def train_xgboost(X_train, y_train, seed):
    try:
        import xgboost as xgb
    except ImportError:
        raise ImportError("XGBoost required: pip install xgboost")
    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        objective='binary:logistic', eval_metric='aucpr',
        random_state=seed, n_jobs=-1, tree_method='hist', verbosity=0,
    )
    model.fit(X_train, y_train)
    return None, model


def predict_xgboost(model, X):
    return model.predict_proba(X)[:, 1]


def train_lr(X_train, y_train, seed, cat_indices):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer

    n_features = X_train.shape[1]
    num_indices = [i for i in range(n_features) if i not in cat_indices]
    # MEMORY FIX: use sparse_output=True for one-hot. With 56k+ rows
    # and 30+ one-hot columns, dense matrices balloon memory; sparse
    # cuts it ~10x. Compatible with sklearn's LR `liblinear` solver.
    pre = ColumnTransformer([
        ('num', StandardScaler(), num_indices),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=True), cat_indices),
    ], sparse_threshold=0.3)   # output will be sparse if >30% sparse
    X_train_t = pre.fit_transform(X_train)
    # MEMORY FIX: liblinear is single-threaded but uses far less memory
    # than lbfgs on wide one-hot data. For binary classification on
    # ~50-60k rows it converges in seconds, well under lbfgs's RAM use.
    model = LogisticRegression(max_iter=2000, C=1.0, random_state=seed,
                               solver='liblinear')
    model.fit(X_train_t, y_train)
    return None, (pre, model)


def predict_lr(model_tup, X):
    pre, model = model_tup
    return model.predict_proba(pre.transform(X))[:, 1]


class FCNN(nn.Module):
    def __init__(self, d_in, hidden=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_fcnn(X_train, y_train, seed, cat_indices, device,
               epochs=50, batch_size=512, lr=1e-3, val_frac=0.15):
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.metrics import average_precision_score

    n_features = X_train.shape[1]
    num_indices = [i for i in range(n_features) if i not in cat_indices]
    pre = ColumnTransformer([
        ('num', StandardScaler(), num_indices),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_indices),
    ])
    X_t = pre.fit_transform(X_train).astype(np.float32)
    y_t = y_train.astype(np.int64)

    rng = np.random.RandomState(seed)
    n = X_t.shape[0]
    idx = rng.permutation(n)
    n_val = int(n * val_frac)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    X_tr = torch.as_tensor(X_t[tr_idx], device=device)
    y_tr = torch.as_tensor(y_t[tr_idx], dtype=torch.float32, device=device)
    X_val = torch.as_tensor(X_t[val_idx], device=device)
    y_val_np = y_t[val_idx]

    torch.manual_seed(seed)
    model = FCNN(d_in=X_t.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    pos_weight = torch.tensor(
        [(y_tr == 0).float().sum() / max(1.0, (y_tr == 1).float().sum())],
        device=device,
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_aucpr, best_state, bad = -1.0, None, 0
    patience = 5
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(X_tr.shape[0], device=device)
        for s in range(0, X_tr.shape[0], batch_size):
            b = perm[s:s + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X_tr[b]), y_tr[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val).cpu().numpy()
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))
        v_aucpr = average_precision_score(y_val_np, val_probs)
        if v_aucpr > best_aucpr:
            best_aucpr = v_aucpr
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return None, (pre, model, device)


def predict_fcnn(model_tup, X):
    pre, model, device = model_tup
    X_t = pre.transform(X).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.as_tensor(X_t, device=device)).cpu().numpy()
    return 1.0 / (1.0 + np.exp(-logits))


CLASSIFIER_REGISTRY = {
    'xgboost': (train_xgboost, predict_xgboost),
    'lr':      (train_lr,      predict_lr),
    'fcnn':    (train_fcnn,    predict_fcnn),
}


# =============================================================================
# Metrics
# =============================================================================

def compute_metrics(y_true, y_pred_proba, f1_threshold=0.5):
    """
    Compute fraud-detection metrics on a binary classifier's predictions.

    Returns
    -------
    dict with:
      - pr_auc: average precision (sklearn's average_precision_score)
      - f1: F1 score at the fixed threshold f1_threshold (default 0.5).
            We use a fixed threshold rather than the F1-maximising threshold
            because the latter implicitly tunes on the test set, which is
            a weak form of leakage. Threshold 0.5 is the standard choice
            for binary classifiers calibrated to predict probabilities.
      - recall_at_90p_precision: recall at the highest threshold where
            precision >= 0.9. Operationally meaningful for fraud screening.
    """
    from sklearn.metrics import (
        average_precision_score, precision_recall_curve, f1_score,
    )

    pr_auc = average_precision_score(y_true, y_pred_proba)

    # F1 at fixed threshold (0.5 by default).
    # Convert probabilities to binary predictions, then standard sklearn F1.
    y_pred_bin = (y_pred_proba >= f1_threshold).astype(int)
    # Defensive zero_division: if the classifier predicts no positives at
    # all (which can happen with severe imbalance + a high threshold),
    # F1 is undefined; sklearn defaults to 0.0 with a warning. We silence
    # it explicitly here.
    f1 = float(f1_score(y_true, y_pred_bin, zero_division=0))

    # Recall at 90% precision.
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    mask = precision >= 0.9
    recall_at_90p = float(recall[mask].max()) if mask.sum() else 0.0

    return {
        'pr_auc': float(pr_auc),
        'f1': f1,
        'recall_at_90p_precision': recall_at_90p,
    }


# =============================================================================
# Per-cell runner
# =============================================================================

def run_one_cell(X_real_train, y_real_train, X_test, y_test,
                 X_synth_class1, n_extra_class1, augmenter_name,
                 classifier_name, cat_indices, seed, device):
    if augmenter_name == 'no_aug':
        X_train, y_train = augment_no_aug(X_real_train, y_real_train)
    elif augmenter_name == 'smote':
        n_target = int((y_real_train == 1).sum() + n_extra_class1)
        X_train, y_train = augment_smote(
            X_real_train, y_real_train, target_n_class1=n_target, seed=seed,
        )
    elif augmenter_name == 'tabdiff':
        X_train, y_train = augment_tabdiff(
            X_real_train, y_real_train, X_synth_class1,
            n_extra_class1=n_extra_class1, seed=seed,
        )
    else:
        raise ValueError(f"Unknown augmenter: {augmenter_name}")

    train_fn, pred_fn = CLASSIFIER_REGISTRY[classifier_name]
    if classifier_name == 'fcnn':
        _, model = train_fn(X_train, y_train, seed=seed,
                            cat_indices=cat_indices, device=device)
    elif classifier_name == 'lr':
        _, model = train_fn(X_train, y_train, seed=seed,
                            cat_indices=cat_indices)
    else:
        _, model = train_fn(X_train, y_train, seed=seed)

    y_pred = pred_fn(model, X_test)
    metrics = compute_metrics(y_test, y_pred)
    metrics['n_train'] = int(len(y_train))
    metrics['n_class1_train'] = int((y_train == 1).sum())
    return metrics


# =============================================================================
# Main + comparison table
# =============================================================================

def print_comparison_table(results, args):
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in results:
        grouped[(r['method'], r['ratio'], r['classifier'])].append(r)

    print()
    print("=" * 100)
    print("PHASE 5 RESULTS (mean +/- std across seeds)")
    print("=" * 100)
    print(f"{'Method':<10} {'Ratio':<7} {'Classifier':<10} "
          f"{'PR-AUC':<16} {'F1@0.5':<16} {'R@90P':<16}")
    print("-" * 100)
    method_order = ['no_aug', 'smote', 'tabdiff']
    for method in method_order:
        if method not in args.methods:
            continue
        ratios = [0.0] if method == 'no_aug' else args.ratios
        for ratio in ratios:
            for clf in args.classifiers:
                key = (method, ratio, clf)
                if key not in grouped:
                    continue
                cells = grouped[key]
                pr = np.array([c['pr_auc'] for c in cells])
                f1 = np.array([c['f1'] for c in cells])
                r90 = np.array([c['recall_at_90p_precision'] for c in cells])
                std_pr = pr.std(ddof=1) if len(pr) > 1 else 0.0
                std_f1 = f1.std(ddof=1) if len(f1) > 1 else 0.0
                std_r90 = r90.std(ddof=1) if len(r90) > 1 else 0.0
                pr_str = f"{pr.mean():.4f} \u00b1 {std_pr:.4f}"
                f1_str = f"{f1.mean():.4f} \u00b1 {std_f1:.4f}"
                r90_str = f"{r90.mean():.4f} \u00b1 {std_r90:.4f}"
                ratio_str = "-" if method == 'no_aug' else f"{ratio:g}x"
                print(f"{method:<10} {ratio_str:<7} {clf:<10} "
                      f"{pr_str:<16} {f1_str:<16} {r90_str:<16}")
    print("=" * 100)
    print("\nReading guide:")
    print("  PR-AUC  : higher is better (standard imbalanced-classification metric)")
    print("  F1@0.5  : F1 score at threshold 0.5; higher is better")
    print("  R@90P   : recall at 90% precision; higher is better")
    print("\nCompare augmentation methods at the same (ratio, classifier) row.")


def main():
    parser = argparse.ArgumentParser(
        description="Phase 5 fraud-detection evaluation."
    )
    parser.add_argument('--synthetic_csv', type=str,
                        default='tabdiff/result/default/phase4/8000/ema/samples.csv')
    parser.add_argument('--real_train_csv', type=str,
                        default='synthetic/default/real.csv')
    parser.add_argument('--real_test_csv', type=str,
                        default='synthetic/default/test.csv')
    parser.add_argument('--ratios', type=float, nargs='+', default=[1.0, 2.0, 5.0])
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--classifiers', type=str, nargs='+',
                        default=['xgboost', 'lr', 'fcnn'],
                        choices=['xgboost', 'lr', 'fcnn'])
    parser.add_argument('--methods', type=str, nargs='+',
                        default=['no_aug', 'smote', 'tabdiff'],
                        choices=['no_aug', 'smote', 'tabdiff'])
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU index for FCNN. -1 for CPU.')
    parser.add_argument('--out_json', type=str,
                        default='tabdiff/result/default/phase5_results.json')
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}') if (args.gpu >= 0 and torch.cuda.is_available()) else torch.device('cpu')
    print(f"Device for FCNN: {device}")

    print(f"\nLoading real train: {args.real_train_csv}")
    header_train, X_real_train, y_real_train = read_csv_typed(args.real_train_csv)
    print(f"  {X_real_train.shape}  class dist: 0={int((y_real_train==0).sum())} 1={int((y_real_train==1).sum())}")

    print(f"Loading real test: {args.real_test_csv}")
    header_test, X_test, y_test = read_csv_typed(args.real_test_csv)
    print(f"  {X_test.shape}  class dist: 0={int((y_test==0).sum())} 1={int((y_test==1).sum())}")

    if 'tabdiff' in args.methods:
        print(f"Loading synthetic: {args.synthetic_csv}")
        header_synth, X_synth, y_synth = read_csv_typed(args.synthetic_csv)
        mask = y_synth == 1
        X_synth_class1 = X_synth[mask]
        print(f"  {X_synth.shape}, after class=1 filter: {X_synth_class1.shape}")
    else:
        X_synth_class1 = None

    cat_indices = detect_categorical_cols(X_real_train, header_train)
    print(f"Detected categorical column indices: {cat_indices}")
    print(f"  (column names: {[header_train[i] for i in cat_indices]})")

    n_real_class1 = int((y_real_train == 1).sum())
    print(f"\nReal class-1 count: {n_real_class1}")
    for r in args.ratios:
        print(f"   {r}x => add {int(n_real_class1 * r)} synthetic defaulters")

    # Calculate total cells for progress display
    total_cells = 0
    for m in args.methods:
        ratio_count = 1 if m == 'no_aug' else len(args.ratios)
        total_cells += ratio_count * len(args.classifiers) * len(args.seeds)
    print(f"\nTotal cells: {total_cells}")
    print("=" * 80)

    # ---------- INCREMENTAL CHECKPOINTING ----------
    # If --out_json already exists from a partial prior run, load the
    # results that completed, and skip cells that have already been
    # successfully evaluated. Lets us resume from a kill/OOM crash.
    completed_keys = set()
    results = []
    if os.path.exists(args.out_json):
        try:
            with open(args.out_json, 'r') as f:
                prev = json.load(f)
            for r in prev.get('results', []):
                # Only treat finished cells (no NaN PR-AUC) as completed.
                if not (isinstance(r.get('pr_auc'), float) and np.isnan(r['pr_auc'])):
                    key = (r['method'], r['ratio'], r['classifier'], r['seed'])
                    completed_keys.add(key)
                    results.append(r)
            print(f"\n[resume] Loaded {len(completed_keys)} previously completed cells "
                  f"from {args.out_json}; will skip those.")
        except Exception as e:
            print(f"[resume] Could not parse existing {args.out_json} ({e}); "
                  "starting fresh.")
            completed_keys = set()
            results = []

    # Save the partial results JSON immediately so we have a baseline file
    # to overwrite. Subsequent saves happen after every cell.
    def _save_partial():
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, 'w') as f:
            json.dump({
                'config': {
                    'synthetic_csv': args.synthetic_csv,
                    'real_train_csv': args.real_train_csv,
                    'real_test_csv': args.real_test_csv,
                    'ratios': args.ratios,
                    'seeds': args.seeds,
                    'classifiers': args.classifiers,
                    'methods': args.methods,
                },
                'n_real_class1': n_real_class1,
                'results': results,
            }, f, indent=2)

    _save_partial()

    cell_idx = 0
    t0 = time.time()
    for method in args.methods:
        ratios_for_method = [0.0] if method == 'no_aug' else args.ratios
        for ratio in ratios_for_method:
            n_extra = int(n_real_class1 * ratio)
            for clf in args.classifiers:
                for seed in args.seeds:
                    cell_idx += 1
                    key = (method, ratio, clf, seed)
                    if key in completed_keys:
                        print(f"\n[{cell_idx}/{total_cells}] method={method:>8}  "
                              f"ratio={ratio:>3}x  clf={clf:<8} seed={seed}  [SKIP - already done]")
                        continue
                    cell_t = time.time()
                    print(f"\n[{cell_idx}/{total_cells}] method={method:>8}  "
                          f"ratio={ratio:>3}x  clf={clf:<8} seed={seed}")
                    try:
                        m = run_one_cell(
                            X_real_train, y_real_train, X_test, y_test,
                            X_synth_class1, n_extra,
                            augmenter_name=method,
                            classifier_name=clf,
                            cat_indices=cat_indices,
                            seed=seed,
                            device=device,
                        )
                    except Exception as e:
                        print(f"  FAILED: {e}")
                        import traceback; traceback.print_exc()
                        m = {
                            'pr_auc': float('nan'), 'f1': float('nan'),
                            'recall_at_90p_precision': float('nan'),
                            'n_train': -1, 'n_class1_train': -1, 'error': str(e),
                        }
                    elapsed = time.time() - cell_t
                    print(f"  PR-AUC={m['pr_auc']:.4f}  F1@0.5={m['f1']:.4f}  "
                          f"R@90P={m['recall_at_90p_precision']:.4f}  "
                          f"({elapsed:.1f}s, n_train={m.get('n_train', '?')})")
                    results.append({
                        'method': method, 'ratio': ratio,
                        'classifier': clf, 'seed': seed, **m,
                    })
                    # INCREMENTAL CHECKPOINT: save after every cell.
                    # If the process is killed, we lose at most one cell.
                    _save_partial()

    print(f"\nAll cells done in {(time.time()-t0)/60:.1f} min")

    # Final save (incremental saves already happened after each cell;
    # this is a no-op confirmation but keeps the same file).
    _save_partial()
    print(f"\nResults JSON saved: {args.out_json}")

    print_comparison_table(results, args)


if __name__ == '__main__':
    main()
