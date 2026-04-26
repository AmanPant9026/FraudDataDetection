# """
# tabdiff/utils/tail_weights.py

# ===============================================================================
# Phase 2 of TabDiff++ - Tail-aware loss weighting
# ===============================================================================

# Purpose
# -------
# This module precomputes (once, before training) two lookup structures:

#   1. Per-numerical-column empirical CDFs. At training time we use them to
#      map each numerical value x_ij to a "tail weight" w_tail(x_ij) that
#      boosts the contribution of rare / extreme values to the loss.

#   2. Per-categorical-column class frequency weights. At training time we
#      use them to map each categorical value c_ij to a "class weight"
#      w_class(c_ij) that boosts rare classes.

# Both precomputations are cached to disk so successive training runs don't
# repeat the work.

# Formulas
# --------
#   w_tail(x)  = 1 + alpha * (2 |F_j(x) - 0.5|)^beta
#   w_class(c) = min( (N / N_c)^gamma, cap )

#   * alpha, beta, gamma, cap are all configurable via the TOML config
#     [tail_aware_loss] section
#   * F_j is the empirical CDF of column j estimated from the TRAIN set
#   * N is the total number of training rows, N_c is the count of class c
#     in the relevant column
#   * cap prevents an ultra-rare class from dominating the gradient

# Design choices
# --------------
# * Empirical CDF is stored as a sorted sample array per column. CDF
#   evaluation uses torch.searchsorted, which is O(log n) per query and
#   runs on GPU, so we never shuttle data to CPU during training.
# * Precomputation happens on CPU with numpy (needs sorting of the whole
#   column; on GPU this is memory-hungry and unnecessary since it's a
#   one-time cost).
# * The cache file is keyed on (dataname, n_train_rows, columns_fingerprint)
#   so that if you change data splits the cache correctly invalidates.
# * All tensors returned at training time are on the same device as the
#   input data - no hidden CPU->GPU copies.
# """

# import os
# import hashlib
# import pickle

# import numpy as np
# import torch


# # =============================================================================
# # Precomputation
# # =============================================================================

# def _fingerprint_columns(x_num_np, x_cat_np):
#     """
#     Small cache-invalidation fingerprint. We don't hash the full array
#     (too slow for large datasets) - instead we hash the shape plus a few
#     sample values. Good enough to detect "data changed" without making
#     startup noticeably slower.
#     """
#     hasher = hashlib.md5()
#     hasher.update(str(x_num_np.shape).encode())
#     hasher.update(str(x_cat_np.shape).encode())
#     # Sample a few values from each column (first 100, last 100, mean)
#     for col in range(x_num_np.shape[1]):
#         h_bytes = np.ascontiguousarray(x_num_np[:100, col]).tobytes()
#         hasher.update(h_bytes)
#         hasher.update(str(float(x_num_np[:, col].mean())).encode())
#     for col in range(x_cat_np.shape[1]):
#         h_bytes = np.ascontiguousarray(x_cat_np[:100, col]).tobytes()
#         hasher.update(h_bytes)
#     return hasher.hexdigest()


# def precompute_tail_statistics(x_num_np, x_cat_np, max_samples_per_column=100_000):
#     """
#     Compute the two lookup structures needed by the tail-weight formulas.

#     Parameters
#     ----------
#     x_num_np : np.ndarray of shape (N, M_num), float
#         Training-set numerical features AFTER TabDiff's preprocessing
#         (i.e. quantile-transformed values, not raw values). We weight
#         *on the pre-noise clean values* because those are what w_tail(x)
#         is evaluating at loss-time - clean x is what gets compared to the
#         predicted clean x in the EDM loss.
#     x_cat_np : np.ndarray of shape (N, M_cat), int
#         Training-set categorical indices, INCLUDING the label column at
#         position 0 (because that's how TabDiff's data pipeline arranges
#         things for classification tasks).
#     max_samples_per_column : int
#         If a column has more than this many distinct values, we subsample
#         to keep memory reasonable. Only matters for extremely large
#         datasets; at Default's scale (24k rows) this is never triggered.

#     Returns
#     -------
#     dict with keys:
#         'sorted_num' : list of np.ndarray, one per numerical column,
#                        sorted values from training set. Used by
#                        torch.searchsorted at training time to compute the
#                        empirical CDF value F_j(x) in O(log N).
#         'class_counts' : list of np.ndarray, one per categorical column,
#                          class_counts[j][c] = count of class c in col j.
#         'n_rows' : int, N. Needed for the (N / N_c)^gamma formula.
#     """
#     assert x_num_np.ndim == 2, "x_num_np must be 2D (N, M_num)"
#     assert x_cat_np.ndim == 2, "x_cat_np must be 2D (N, M_cat)"
#     n_rows = x_num_np.shape[0]

#     # ---- Numerical: sorted values per column ---------------------------
#     sorted_num = []
#     for j in range(x_num_np.shape[1]):
#         col = x_num_np[:, j]
#         if col.size > max_samples_per_column:
#             # Subsample for memory. Sampling uniformly doesn't change the
#             # empirical CDF (in expectation) for reasonable sample sizes.
#             idx = np.random.choice(col.size, size=max_samples_per_column,
#                                    replace=False)
#             col = col[idx]
#         # np.sort is ~O(N log N) but only runs once per training run.
#         sorted_col = np.sort(col).astype(np.float32, copy=False)
#         sorted_num.append(sorted_col)

#     # ---- Categorical: class counts per column --------------------------
#     class_counts = []
#     for j in range(x_cat_np.shape[1]):
#         col = x_cat_np[:, j].astype(np.int64, copy=False)
#         # bincount requires non-negative ints; categorical indices
#         # produced by TabDiff's preprocessing are always non-negative.
#         # We allocate to max+1 so every class (including the mask class
#         # later added by TabDiff) has a defined count.
#         counts = np.bincount(col)
#         class_counts.append(counts.astype(np.float32))

#     return {
#         'sorted_num': sorted_num,
#         'class_counts': class_counts,
#         'n_rows': int(n_rows),
#     }


# def save_tail_statistics(stats, cache_path):
#     """
#     Persist the precomputed tail statistics to disk so subsequent training
#     runs can skip the precompute step.
#     """
#     os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
#     with open(cache_path, 'wb') as f:
#         pickle.dump(stats, f)


# def load_or_compute_tail_statistics(
#         x_num_np, x_cat_np, cache_path, force_recompute=False):
#     """
#     Load cached statistics if they exist and match the data fingerprint,
#     otherwise compute fresh and write the cache.

#     Returns the statistics dict plus a boolean `from_cache` for logging.
#     """
#     expected_fp = _fingerprint_columns(x_num_np, x_cat_np)
#     if (not force_recompute) and os.path.exists(cache_path):
#         try:
#             with open(cache_path, 'rb') as f:
#                 cached = pickle.load(f)
#             if cached.get('fingerprint') == expected_fp:
#                 stats = {k: v for k, v in cached.items() if k != 'fingerprint'}
#                 return stats, True
#             else:
#                 print(f"[tail_weights] Cache {cache_path} fingerprint mismatch; "
#                       "recomputing.")
#         except Exception as e:
#             print(f"[tail_weights] Failed to read cache ({e}); recomputing.")

#     stats = precompute_tail_statistics(x_num_np, x_cat_np)
#     to_save = dict(stats)
#     to_save['fingerprint'] = expected_fp
#     save_tail_statistics(to_save, cache_path)
#     return stats, False


# # =============================================================================
# # Runtime: torch tensors for fast GPU lookup
# # =============================================================================

# class TailWeightLookup:
#     """
#     GPU-resident lookup structure that converts numerical values and
#     categorical indices into their tail / class weights in O(log N) and
#     O(1) respectively.

#     One instance per dataset. Create at training start, call at every
#     step (nearly free).
#     """
#     def __init__(self, stats, device, cfg):
#         """
#         Parameters
#         ----------
#         stats : dict
#             Output of precompute_tail_statistics.
#         device : torch.device
#             GPU where the lookups should live. We push everything to
#             device once so every batch avoids host<->device transfers.
#         cfg : dict
#             Subsection of the TOML config, typically
#             raw_config['tail_aware_loss'].
#             Expected keys: 'alpha', 'beta', 'class_balance_gamma',
#             'class_balance_cap'.
#         """
#         self.enabled = bool(cfg.get('enabled', False))
#         self.alpha = float(cfg.get('alpha', 2.0))
#         self.beta = float(cfg.get('beta', 2.0))
#         self.gamma = float(cfg.get('class_balance_gamma', 0.0))
#         self.cap = float(cfg.get('class_balance_cap', 10.0))

#         self.n_rows = stats['n_rows']

#         # Move sorted numerical arrays onto device as float32 tensors.
#         self.sorted_num = [
#             torch.as_tensor(arr, dtype=torch.float32, device=device)
#             for arr in stats['sorted_num']
#         ]

#         # Class counts: variable length per column (different K per col).
#         self.class_counts = [
#             torch.as_tensor(arr, dtype=torch.float32, device=device)
#             for arr in stats['class_counts']
#         ]

#         # Precompute per-class weight tensors once.
#         self.class_weights = []
#         for counts in self.class_counts:
#             # Guard against zero counts (a class that never appears).
#             # Set to 1.0 so the weight is 1 for these.
#             safe_counts = torch.where(counts > 0, counts, torch.ones_like(counts))
#             # (N / N_c)^gamma, capped
#             w = (self.n_rows / safe_counts).pow(self.gamma)
#             w = torch.clamp(w, max=self.cap)
#             # Unseen classes get weight 1 (neutral).
#             w = torch.where(counts > 0, w, torch.ones_like(w))
#             self.class_weights.append(w)

#     # ---------------------------------------------------------------
#     # Numerical tail weights
#     # ---------------------------------------------------------------
#     def compute_numerical_tail_weights(self, x_num):
#         """
#         Compute the per-sample per-column tail weights for numerical
#         values.

#         Parameters
#         ----------
#         x_num : Tensor of shape (B, M_num), float, on `self.device`
#             The CLEAN numerical values (not the noised ones). We weight
#             by position in the clean distribution because that's the
#             "true" value the tail-weighting is supposed to boost.

#         Returns
#         -------
#         w : Tensor of shape (B, M_num), float
#             Tail weights in [1, 1+alpha]. Element-wise multiply this
#             into the per-element EDM loss.
#         """
#         if not self.enabled:
#             return torch.ones_like(x_num)

#         B, M_num = x_num.shape
#         assert M_num == len(self.sorted_num), \
#             f"x_num has {M_num} cols but we precomputed {len(self.sorted_num)} "

#         out = torch.empty_like(x_num)
#         for j in range(M_num):
#             sorted_col = self.sorted_num[j]
#             N_j = sorted_col.shape[0]
#             # searchsorted returns the insertion index for each value -
#             # exactly the empirical rank, so empirical CDF = rank / N.
#             ranks = torch.searchsorted(sorted_col, x_num[:, j].contiguous())
#             ranks = ranks.clamp(0, N_j)
#             F = ranks.float() / float(max(N_j, 1))
#             tail_dist = (2.0 * (F - 0.5)).abs()
#             out[:, j] = 1.0 + self.alpha * tail_dist.pow(self.beta)
#         return out

#     # ---------------------------------------------------------------
#     # Categorical class weights
#     # ---------------------------------------------------------------
#     def compute_categorical_class_weights(self, x_cat):
#         """
#         Parameters
#         ----------
#         x_cat : LongTensor of shape (B, M_cat), on `self.device`
#             The CLEAN categorical indices (not the mask-augmented ones).
#             Index at column j must be in [0, K_j).

#         Returns
#         -------
#         w : Tensor of shape (B, M_cat), float
#             Per-sample class weights. Multiply this into the per-
#             element absorbed categorical loss.
#         """
#         if not self.enabled or self.gamma == 0.0:
#             # gamma == 0 means the formula reduces to 1.0 for every
#             # class; skip the lookup entirely for speed.
#             return torch.ones_like(x_cat, dtype=torch.float32)

#         B, M_cat = x_cat.shape
#         assert M_cat == len(self.class_weights), \
#             f"x_cat has {M_cat} cols but we precomputed {len(self.class_weights)}"

#         out = torch.empty((B, M_cat), dtype=torch.float32, device=x_cat.device)
#         for j in range(M_cat):
#             col_idx = x_cat[:, j].long()
#             Kj = self.class_weights[j].shape[0]
#             safe_idx = col_idx.clamp(0, Kj - 1)
#             out[:, j] = self.class_weights[j][safe_idx]
#         return out


# # =============================================================================
# # Convenience: disabled lookup (used when enabled=false - returns 1 tensors)
# # =============================================================================

# class IdentityTailWeightLookup:
#     """
#     Null-object lookup used when tail weighting is disabled in the config.
#     Every method returns a tensor of ones of the right shape, so the
#     training code can multiply unconditionally without branching on flags.
#     """
#     enabled = False

#     def compute_numerical_tail_weights(self, x_num):
#         return torch.ones_like(x_num)

#     def compute_categorical_class_weights(self, x_cat):
#         return torch.ones_like(x_cat, dtype=torch.float32)


"""
tabdiff/utils/tail_weights.py

===============================================================================
Phase 2 tail-aware loss weighting  (v2: adds sample-average normalization)
===============================================================================

Changes from v1
---------------
Adds a `normalize_batch_mean` flag to TailWeightLookup. When True, the
weights returned by compute_numerical_tail_weights and
compute_categorical_class_weights are divided by their batch mean, so
the batch-average weight is exactly 1.0.

Motivation: in v1 the total loss magnitude grew with how many tail/rare
samples happened to land in a batch, interacting badly with EDM's own
sigma-weighting. Dividing by the batch mean preserves the RELATIVE
up-weighting of tails vs median (which is the point) while keeping the
overall gradient magnitude comparable to unweighted training. This is
standard practice in importance-weighted SGD.

Everything else is identical to v1.
"""

import os
import hashlib
import pickle

import numpy as np
import torch


# =============================================================================
# Precomputation (unchanged from v1)
# =============================================================================

def _fingerprint_columns(x_num_np, x_cat_np):
    hasher = hashlib.md5()
    hasher.update(str(x_num_np.shape).encode())
    hasher.update(str(x_cat_np.shape).encode())
    for col in range(x_num_np.shape[1]):
        h_bytes = np.ascontiguousarray(x_num_np[:100, col]).tobytes()
        hasher.update(h_bytes)
        hasher.update(str(float(x_num_np[:, col].mean())).encode())
    for col in range(x_cat_np.shape[1]):
        h_bytes = np.ascontiguousarray(x_cat_np[:100, col]).tobytes()
        hasher.update(h_bytes)
    return hasher.hexdigest()


def precompute_tail_statistics(x_num_np, x_cat_np, max_samples_per_column=100_000):
    assert x_num_np.ndim == 2, "x_num_np must be 2D (N, M_num)"
    assert x_cat_np.ndim == 2, "x_cat_np must be 2D (N, M_cat)"
    n_rows = x_num_np.shape[0]

    sorted_num = []
    for j in range(x_num_np.shape[1]):
        col = x_num_np[:, j]
        if col.size > max_samples_per_column:
            idx = np.random.choice(col.size, size=max_samples_per_column,
                                   replace=False)
            col = col[idx]
        sorted_col = np.sort(col).astype(np.float32, copy=False)
        sorted_num.append(sorted_col)

    class_counts = []
    for j in range(x_cat_np.shape[1]):
        col = x_cat_np[:, j].astype(np.int64, copy=False)
        counts = np.bincount(col)
        class_counts.append(counts.astype(np.float32))

    return {
        'sorted_num': sorted_num,
        'class_counts': class_counts,
        'n_rows': int(n_rows),
    }


def save_tail_statistics(stats, cache_path):
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    with open(cache_path, 'wb') as f:
        pickle.dump(stats, f)


def load_or_compute_tail_statistics(
        x_num_np, x_cat_np, cache_path, force_recompute=False):
    expected_fp = _fingerprint_columns(x_num_np, x_cat_np)
    if (not force_recompute) and os.path.exists(cache_path):
        try:
            with open(cache_path, 'rb') as f:
                cached = pickle.load(f)
            if cached.get('fingerprint') == expected_fp:
                stats = {k: v for k, v in cached.items() if k != 'fingerprint'}
                return stats, True
            else:
                print(f"[tail_weights] Cache {cache_path} fingerprint mismatch; "
                      "recomputing.")
        except Exception as e:
            print(f"[tail_weights] Failed to read cache ({e}); recomputing.")

    stats = precompute_tail_statistics(x_num_np, x_cat_np)
    to_save = dict(stats)
    to_save['fingerprint'] = expected_fp
    save_tail_statistics(to_save, cache_path)
    return stats, False


# =============================================================================
# Runtime lookup
# =============================================================================

class TailWeightLookup:
    """
    GPU-resident weight lookup with an optional batch-mean normalization
    step introduced in v2.

    Parameters
    ----------
    normalize_batch_mean : bool
        If True (the Approach-A fix), divide weights by the current
        batch's mean weight so the batch-average is exactly 1.0. This
        preserves relative tail vs median weighting but prevents the
        overall loss magnitude from growing on tail-heavy batches.
        If False, behaves exactly like v1 (unnormalised).
    """
    def __init__(self, stats, device, cfg):
        self.enabled = bool(cfg.get('enabled', False))
        self.alpha = float(cfg.get('alpha', 2.0))
        self.beta = float(cfg.get('beta', 2.0))
        self.gamma = float(cfg.get('class_balance_gamma', 0.0))
        self.cap = float(cfg.get('class_balance_cap', 10.0))
        # NEW in v2 - default False to preserve v1 behaviour when the
        # flag is absent from the config.
        self.normalize_batch_mean = bool(cfg.get('normalize_batch_mean', False))

        self.n_rows = stats['n_rows']

        self.sorted_num = [
            torch.as_tensor(arr, dtype=torch.float32, device=device)
            for arr in stats['sorted_num']
        ]

        self.class_counts = [
            torch.as_tensor(arr, dtype=torch.float32, device=device)
            for arr in stats['class_counts']
        ]

        self.class_weights = []
        for counts in self.class_counts:
            safe_counts = torch.where(counts > 0, counts, torch.ones_like(counts))
            w = (self.n_rows / safe_counts).pow(self.gamma)
            w = torch.clamp(w, max=self.cap)
            w = torch.where(counts > 0, w, torch.ones_like(w))
            self.class_weights.append(w)

    @staticmethod
    def _normalize_mean(w, eps=1e-8):
        """
        Divide a weight tensor by its mean, so the mean becomes 1.
        eps guards against degenerate all-zero batches (shouldn't
        happen in practice).
        """
        m = w.mean()
        if m < eps:
            return w
        return w / m

    def compute_numerical_tail_weights(self, x_num):
        if not self.enabled:
            return torch.ones_like(x_num)

        B, M_num = x_num.shape
        assert M_num == len(self.sorted_num), \
            f"x_num has {M_num} cols but we precomputed {len(self.sorted_num)}"

        out = torch.empty_like(x_num)
        for j in range(M_num):
            sorted_col = self.sorted_num[j]
            N_j = sorted_col.shape[0]
            ranks = torch.searchsorted(sorted_col, x_num[:, j].contiguous())
            ranks = ranks.clamp(0, N_j)
            F = ranks.float() / float(max(N_j, 1))
            tail_dist = (2.0 * (F - 0.5)).abs()
            out[:, j] = 1.0 + self.alpha * tail_dist.pow(self.beta)

        if self.normalize_batch_mean:
            # Normalize the WHOLE 2D tensor to mean 1. We do the normalization
            # at the per-batch level (over all samples * columns) rather than
            # per-column, because the EDM loss reduces over both dims and the
            # relative weighting we care about is "this sample x column is a
            # tail" vs "that one isn't", not column-wise balancing.
            out = self._normalize_mean(out)
        return out

    def compute_categorical_class_weights(self, x_cat):
        if not self.enabled or self.gamma == 0.0:
            return torch.ones_like(x_cat, dtype=torch.float32)

        B, M_cat = x_cat.shape
        assert M_cat == len(self.class_weights), \
            f"x_cat has {M_cat} cols but we precomputed {len(self.class_weights)}"

        out = torch.empty((B, M_cat), dtype=torch.float32, device=x_cat.device)
        for j in range(M_cat):
            col_idx = x_cat[:, j].long()
            Kj = self.class_weights[j].shape[0]
            safe_idx = col_idx.clamp(0, Kj - 1)
            out[:, j] = self.class_weights[j][safe_idx]

        if self.normalize_batch_mean:
            out = self._normalize_mean(out)
        return out


class IdentityTailWeightLookup:
    """Returns ones of the right shape, used when Phase 2 is disabled."""
    enabled = False

    def compute_numerical_tail_weights(self, x_num):
        return torch.ones_like(x_num)

    def compute_categorical_class_weights(self, x_cat):
        return torch.ones_like(x_cat, dtype=torch.float32)
