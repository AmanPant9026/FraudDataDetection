"""
tabdiff/utils/class_conditioning.py

===============================================================================
Class-conditioning helpers (Phase 1 of TabDiff++)
===============================================================================

Y-handling approach (locked after discussion)
---------------------------------------------
TabDiff's data pipeline prepends the label `y` as the FIRST categorical
column of every row - see src/data.py::transform_dataset and utils_train.py
::make_dataset's use of concat_y_to_X. The downstream diffusion model
therefore already sees `y` as "just another column" to denoise.

Rather than refactoring the entire data pipeline (which would break
bit-compatibility with the published TabDiff baseline), we take the
minimum-surgery approach:

  1. Training: we extract `y` from the first categorical column and pass
     it to the denoising MLP as a conditioning signal, *in addition to*
     leaving it in the row. This way the model learns dynamics that
     explicitly depend on the class label, without needing any changes to
     the data loader.

  2. Sampling: we can either
        (a) let y be denoised freely alongside everything else (equivalent
            to the TabDiff baseline - unconditional generation), or
        (b) fix y to a target value at every denoising step (inpainting-
            style) to obtain class-conditional samples.
     Option (b) is the standard MDLM inpainting procedure. We implement it
     in unified_ctime_diffusion.sample() under a flag.

This module contains only the tiny helpers that are shared between training
and sampling paths.
"""

import torch


def extract_label_from_cat(x_cat, label_col_index=0):
    """
    Pull the label column out of the categorical tensor.

    Parameters
    ----------
    x_cat : LongTensor of shape (B, M_cat)
        Categorical columns. TabDiff's data pipeline guarantees that the
        label (for classification tasks) lives at column 0.
    label_col_index : int
        Column index of the label. Defaulted to 0 because that's what
        concat_y_to_X produces. Exposed as a parameter so we can unit-test.

    Returns
    -------
    LongTensor of shape (B,)
        Class labels, safe to feed to nn.Embedding directly.
    """
    if x_cat.ndim != 2:
        raise ValueError(f"x_cat must be 2D (B, M_cat); got shape {tuple(x_cat.shape)}")
    if x_cat.shape[1] <= label_col_index:
        raise ValueError(
            f"x_cat has {x_cat.shape[1]} columns but label_col_index={label_col_index}. "
            "Is this dataset really classification? Regression datasets do not "
            "store y in x_cat."
        )
    # .long() is already the expected dtype for x_cat but we enforce it
    # defensively - nn.Embedding silently produces garbage on float indices.
    return x_cat[:, label_col_index].long()


def force_column_value(x_cat, col_index, value):
    """
    Return a copy of x_cat with column `col_index` overwritten by `value`.
    Used at sampling time to lock the label column to the target class.

    We avoid in-place modification because the tensor may be held by the
    MDLM sampler's "copy_flag" logic elsewhere in the reverse step.

    Parameters
    ----------
    x_cat : LongTensor (B, M_cat)
    col_index : int
    value : int
        Scalar class index to broadcast into the column.

    Returns
    -------
    LongTensor, same shape/dtype as x_cat
    """
    out = x_cat.clone()
    out[:, col_index] = value
    return out
