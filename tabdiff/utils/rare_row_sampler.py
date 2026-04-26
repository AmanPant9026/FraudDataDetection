"""
tabdiff/utils/rare_row_sampler.py

===============================================================================
Phase 2 - Approach B: Batch-composition reweighting (SMOTE-style)
===============================================================================

Instead of reweighting the loss (Approach A), we reweight how often each
training row appears in a batch. Tail / minority rows are sampled more
often, the loss stays unweighted. This is semantically closer to SMOTE's
classical approach: the training signal is moved by changing WHAT the
model sees rather than HOW the model weights what it sees.

Why this can behave better than loss reweighting
-------------------------------------------------
In loss reweighting, gradient magnitude for a batch depends on what's
in the batch (tail-heavy batches -> big gradients). Optimisers like Adam
have moment buffers that assume approximately stationary gradient
magnitudes; unstable magnitudes destabilise training. Batch-composition
reweighting keeps magnitudes stable (the per-sample loss is unchanged)
and only shifts WHICH samples drive the gradient, which is what the
optimiser expects.

How it works
------------
1. Offline, precompute a per-row "importance" score in [0, +inf):
     r_i = 1 + alpha * (mean over numerical cols of tail_weight)
                + gamma-like boost if any categorical col is rare
2. Convert to a sampling probability p_i = r_i / sum(r)
3. Use torch.utils.data.WeightedRandomSampler(p, replacement=True)

With replacement sampling is important: it lets rare rows be drawn more
than once per epoch (which is the whole point). Without-replacement
sampling would just reorder the same rows, doing nothing.
"""

import os
import pickle

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

from tabdiff.utils.tail_weights import precompute_tail_statistics


def _numerical_tail_score_per_row(x_num_np, sorted_num, alpha, beta):
    """
    Per-row scalar tail score. For each row, compute the tail weight
    for each numerical column, then average across columns.

    Returns np.ndarray of shape (N,).
    """
    N, M_num = x_num_np.shape
    assert M_num == len(sorted_num)
    per_row_avg = np.zeros(N, dtype=np.float32)
    for j in range(M_num):
        sorted_col = sorted_num[j]
        N_j = sorted_col.size
        ranks = np.searchsorted(sorted_col, x_num_np[:, j])
        ranks = np.clip(ranks, 0, N_j)
        F = ranks.astype(np.float32) / float(max(N_j, 1))
        tail_dist = np.abs(2.0 * (F - 0.5))
        col_w = 1.0 + alpha * np.power(tail_dist, beta)
        per_row_avg += col_w
    per_row_avg /= M_num
    return per_row_avg


def _categorical_rarity_score_per_row(x_cat_np, class_counts, gamma, cap):
    """
    Per-row scalar categorical rarity score. For each column, look up
    the class-balance weight for that row's class, then take the MAX
    across columns (not the mean) so having ANY one rare category
    boosts the row.

    Max rather than mean because: on Default, a row with PAY_0 = 7
    (delinquent 7 months, rare) is an informative defaulter example
    regardless of what the other categoricals say; we don't want
    common SEX / EDUCATION values to dilute the rarity signal.

    Returns np.ndarray of shape (N,).
    """
    N, M_cat = x_cat_np.shape
    assert M_cat == len(class_counts)
    # precompute per-class weights once, column by column
    per_col_w = []
    for j in range(M_cat):
        counts = class_counts[j]
        safe = np.where(counts > 0, counts, 1.0)
        w = np.power(counts.sum() / safe, gamma)
        w = np.clip(w, None, cap)
        w = np.where(counts > 0, w, 1.0)
        per_col_w.append(w.astype(np.float32))

    out = np.ones(N, dtype=np.float32)
    for j in range(M_cat):
        col_idx = x_cat_np[:, j].astype(np.int64)
        col_idx = np.clip(col_idx, 0, per_col_w[j].size - 1)
        row_w = per_col_w[j][col_idx]
        out = np.maximum(out, row_w)
    return out


def compute_row_importance(
        x_num_np, x_cat_np,
        alpha=2.0, beta=2.0, gamma=0.5, cap=10.0,
        combine='product',
):
    """
    Compute a per-row importance score from numerical tail position
    and categorical class frequency.

    Parameters
    ----------
    combine : 'product' or 'sum'
        How to combine the numerical and categorical scores per row.
        'product' - stricter; a row must be unusual in BOTH senses to
                    get a big boost. On Default this often means
                    "defaulter with tail LIMIT_BAL".
        'sum'     - lenient; EITHER source can lift a row.

    Returns
    -------
    importance : np.ndarray (N,), positive floats, NOT normalised
    """
    stats = precompute_tail_statistics(x_num_np, x_cat_np)

    num_score = _numerical_tail_score_per_row(
        x_num_np, stats['sorted_num'], alpha=alpha, beta=beta,
    )
    cat_score = _categorical_rarity_score_per_row(
        x_cat_np, stats['class_counts'], gamma=gamma, cap=cap,
    )

    if combine == 'product':
        importance = num_score * cat_score
    elif combine == 'sum':
        importance = num_score + cat_score
    else:
        raise ValueError(f"Unknown combine mode: {combine}")
    return importance


def load_or_compute_row_importance(
        x_num_np, x_cat_np, cache_path, force_recompute=False, **kwargs):
    """
    Same cache protocol as tail_weights.load_or_compute_tail_statistics,
    but for per-row importance scores. Keyed on dataset fingerprint +
    the hyperparameters used, so changing alpha/gamma invalidates the
    cache correctly.
    """
    from tabdiff.utils.tail_weights import _fingerprint_columns
    data_fp = _fingerprint_columns(x_num_np, x_cat_np)
    hp_fp = str(sorted(kwargs.items()))

    if (not force_recompute) and os.path.exists(cache_path):
        try:
            with open(cache_path, 'rb') as f:
                cached = pickle.load(f)
            if cached.get('data_fingerprint') == data_fp and \
               cached.get('hp_fingerprint') == hp_fp:
                return cached['importance'], True
            else:
                print(f"[rare_row_sampler] Cache {cache_path} fingerprint mismatch; "
                      "recomputing.")
        except Exception as e:
            print(f"[rare_row_sampler] Failed to read cache ({e}); recomputing.")

    importance = compute_row_importance(x_num_np, x_cat_np, **kwargs)
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    with open(cache_path, 'wb') as f:
        pickle.dump({
            'data_fingerprint': data_fp,
            'hp_fingerprint': hp_fp,
            'importance': importance,
        }, f)
    return importance, False


def build_weighted_sampler(importance, n_samples_per_epoch, temperature=1.0):
    """
    Build a torch WeightedRandomSampler from per-row importance scores.

    Parameters
    ----------
    importance : np.ndarray (N,)
    n_samples_per_epoch : int
        How many samples the DataLoader should draw per "epoch".
        Typically N (the dataset size) so one epoch still traverses
        roughly N examples in expectation.
    temperature : float > 0
        Exponent applied to the importance before sampling. 1.0 uses
        importance directly; <1 softens the distribution (closer to
        uniform); >1 sharpens (rare rows even more overrepresented).

    Returns
    -------
    sampler : torch.utils.data.WeightedRandomSampler
    """
    imp = np.asarray(importance, dtype=np.float64)
    if temperature != 1.0:
        imp = np.power(imp, temperature)
    # WeightedRandomSampler requires a double tensor; it internally
    # normalises so we don't need to.
    probs = torch.as_tensor(imp, dtype=torch.double)
    return WeightedRandomSampler(
        weights=probs,
        num_samples=int(n_samples_per_epoch),
        replacement=True,
    )
