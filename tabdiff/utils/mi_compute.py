"""
tabdiff/utils/mi_compute.py

===============================================================================
Phase 3 - Per-class mutual information (MI) matrices for attention bias
===============================================================================

Purpose
-------
Compute, once before training, a column-pair mutual information matrix
for each class (defaulter / non-defaulter on Default). At training and
sampling time, these matrices are used as additive biases on the
encoder's attention logits, so column pairs that are empirically
correlated within a given class get more attention weight in that class.

Why per-class
-------------
Defaulter rows have DIFFERENT joint patterns from non-defaulter rows.
PAY_0 and PAY_2 might be tightly correlated for defaulters
(delinquency persists) but not for non-defaulters (most have PAY_0 = 0
regardless). A single global MI matrix would average over both classes
and miss this asymmetry.

Storage format
--------------
After precompute:
    mi[class] : np.ndarray of shape (n_cols, n_cols)
        Symmetric, non-negative, diagonal=0.
        Normalised to [0, 1] by dividing by max(MI) so the runtime
        "scale" knob is interpretable as a logit-bias magnitude.

Column ordering = [numerical 0..n_num-1, categorical 0..n_cat-1],
matching what the diffusion model sees internally after Tokenizer.
"""

import os
import pickle
import warnings

import numpy as np


# =============================================================================
# Pairwise MI helpers
# =============================================================================

def _mi_num_num(x, y, n_neighbors=3):
    """MI between two continuous columns via sklearn's k-NN estimator."""
    from sklearn.feature_selection import mutual_info_regression
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mi = mutual_info_regression(
            x.reshape(-1, 1), y, n_neighbors=n_neighbors,
            random_state=0,
        )
    return float(mi[0])


def _mi_cat_cat(x, y):
    """Exact discrete MI between two categorical columns."""
    x_vals, x_idx = np.unique(x, return_inverse=True)
    y_vals, y_idx = np.unique(y, return_inverse=True)
    nx, ny = len(x_vals), len(y_vals)
    N = len(x)

    contingency = np.zeros((nx, ny), dtype=np.float64)
    np.add.at(contingency, (x_idx, y_idx), 1)
    pxy = contingency / N

    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)

    nonzero = pxy > 0
    ratio = np.zeros_like(pxy)
    denom = px * py
    valid = nonzero & (denom > 0)
    ratio[valid] = pxy[valid] / denom[valid]

    log_ratio = np.zeros_like(pxy)
    log_ratio[valid] = np.log(ratio[valid])
    mi = float((pxy * log_ratio).sum())
    return max(mi, 0.0)


def _mi_num_cat(x_num, y_cat, n_neighbors=3):
    """MI between continuous x and categorical y via sklearn."""
    from sklearn.feature_selection import mutual_info_classif
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mi = mutual_info_classif(
            x_num.reshape(-1, 1), y_cat, n_neighbors=n_neighbors,
            random_state=0,
        )
    return float(mi[0])


# =============================================================================
# Full MI matrix
# =============================================================================

def compute_class_mi_matrix(x_num, x_cat, label, target_class, n_neighbors=3):
    """
    Returns (n_num + n_cat, n_num + n_cat) symmetric MI matrix for one class,
    normalised to [0, 1] by max.

    Diagonal is 0 (self-attention shouldn't get extra MI bias). Returns a
    zero matrix if too few rows of the target class exist.
    """
    mask = label == target_class
    if mask.sum() < 50:
        warnings.warn(
            f"Only {mask.sum()} rows of class {target_class}; "
            "returning zero MI matrix (bias becomes a no-op for this class)."
        )
        n_total = x_num.shape[1] + x_cat.shape[1]
        return np.zeros((n_total, n_total), dtype=np.float32)

    xn = x_num[mask]
    xc = x_cat[mask].astype(np.int64)
    n_num = xn.shape[1]
    n_cat = xc.shape[1]
    n_total = n_num + n_cat
    M = np.zeros((n_total, n_total), dtype=np.float64)

    for i in range(n_num):
        for j in range(i + 1, n_num):
            mi = _mi_num_num(xn[:, i], xn[:, j], n_neighbors=n_neighbors)
            M[i, j] = mi
            M[j, i] = mi

    for i in range(n_num):
        for j in range(n_cat):
            mi = _mi_num_cat(xn[:, i], xc[:, j], n_neighbors=n_neighbors)
            M[i, n_num + j] = mi
            M[n_num + j, i] = mi

    for i in range(n_cat):
        for j in range(i + 1, n_cat):
            mi = _mi_cat_cat(xc[:, i], xc[:, j])
            M[n_num + i, n_num + j] = mi
            M[n_num + j, n_num + i] = mi

    M_max = M.max()
    if M_max > 0:
        M = M / M_max
    return M.astype(np.float32)


# =============================================================================
# Cache + load
# =============================================================================

def _fingerprint(x_num, x_cat, label):
    import hashlib
    h = hashlib.md5()
    h.update(str(x_num.shape).encode())
    h.update(str(x_cat.shape).encode())
    h.update(np.ascontiguousarray(x_num[:100]).tobytes())
    h.update(np.ascontiguousarray(x_cat[:100]).tobytes())
    h.update(np.ascontiguousarray(label[:100]).tobytes())
    return h.hexdigest()


def load_or_compute_class_mi(
        x_num, x_cat, label, n_classes, cache_path,
        n_neighbors=3, force_recompute=False,
):
    """Load cached MI matrices if fingerprint matches, else recompute and save."""
    fp = _fingerprint(x_num, x_cat, label)
    if (not force_recompute) and os.path.exists(cache_path):
        try:
            with open(cache_path, 'rb') as f:
                cached = pickle.load(f)
            if cached.get('fingerprint') == fp \
               and cached.get('n_classes') == n_classes:
                return cached['mi_per_class'], True
            print(f"[mi_compute] Cache {cache_path} fingerprint mismatch; recomputing.")
        except Exception as e:
            print(f"[mi_compute] Cache read failed ({e}); recomputing.")

    mi_per_class = []
    for c in range(n_classes):
        print(f"[mi_compute] computing MI matrix for class {c} ...")
        M = compute_class_mi_matrix(x_num, x_cat, label, c,
                                    n_neighbors=n_neighbors)
        mi_per_class.append(M)
        off_diag = M[np.triu_indices_from(M, k=1)]
        print(f"[mi_compute]   class {c}: shape={M.shape}, "
              f"max={M.max():.3f}, mean(off-diag)={off_diag.mean():.3f}")

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    with open(cache_path, 'wb') as f:
        pickle.dump({
            'fingerprint': fp,
            'n_classes': n_classes,
            'mi_per_class': mi_per_class,
        }, f)
    return mi_per_class, False


# =============================================================================
# Runtime: GPU-resident lookup
# =============================================================================

class MIBiasTable:
    """
    GPU-resident per-class MI matrices, providing batch_bias(y) -> (B, N, N).

    Used by our modified MultiheadAttention as an additive bias on
    pre-softmax attention logits. Scale 1.0 means the most-correlated
    column pair gets +1.0 logit bias (post-softmax ~e^1 ≈ 2.7× more
    attention). Scale 0.0 = no bias.
    """
    enabled = True

    def __init__(self, mi_per_class, device, scale=1.0):
        import torch
        self.device = device
        self.scale = float(scale)
        sizes = {m.shape for m in mi_per_class}
        if len(sizes) != 1:
            raise ValueError(f"Inconsistent MI matrix shapes: {sizes}")
        stacked = np.stack(mi_per_class, axis=0).astype(np.float32)
        self.table = torch.as_tensor(stacked, device=device)  # (C, N, N)

    def batch_bias(self, y):
        """
        y    : LongTensor (B,)
        returns : Tensor (B, N, N) - per-row attention-logit bias
        """
        import torch
        if y is None:
            return None
        return self.table[y.long()] * self.scale


class IdentityMIBiasTable:
    """No-op when MI bias is disabled."""
    enabled = False
    scale = 0.0

    def batch_bias(self, y):
        return None
