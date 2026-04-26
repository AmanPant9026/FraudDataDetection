"""
tests/test_tail_weights.py

Sanity checks for tail_weights.py. These are standalone: you can run
them without the full TabDiff training pipeline.

Run:
    cd /path/to/TabDiff
    python tests/test_tail_weights.py
"""

import numpy as np
import torch
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tabdiff.utils.tail_weights import (
    precompute_tail_statistics,
    TailWeightLookup,
    IdentityTailWeightLookup,
)


def test_numerical_tail_weight_shape():
    """Output shape must match input shape (B, M_num)."""
    x_num_np = np.random.randn(100, 3).astype(np.float32)
    x_cat_np = np.random.randint(0, 5, size=(100, 2))
    stats = precompute_tail_statistics(x_num_np, x_cat_np)

    device = torch.device('cpu')
    cfg = {'enabled': True, 'alpha': 2.0, 'beta': 2.0,
           'class_balance_gamma': 0.5, 'class_balance_cap': 10.0}
    lookup = TailWeightLookup(stats, device, cfg)

    x = torch.tensor(np.random.randn(7, 3), dtype=torch.float32)
    w = lookup.compute_numerical_tail_weights(x)
    assert w.shape == (7, 3)
    assert (w >= 1.0 - 1e-5).all()
    assert (w <= 1.0 + 2.0 + 1e-5).all()
    print("OK  test_numerical_tail_weight_shape")


def test_median_value_gets_weight_one():
    """A sample exactly at the empirical median should get ~weight 1."""
    x_num_np = np.arange(1000).astype(np.float32).reshape(-1, 1)
    x_cat_np = np.zeros((1000, 1), dtype=np.int64)
    stats = precompute_tail_statistics(x_num_np, x_cat_np)

    cfg = {'enabled': True, 'alpha': 2.0, 'beta': 2.0,
           'class_balance_gamma': 0.0, 'class_balance_cap': 10.0}
    lookup = TailWeightLookup(stats, torch.device('cpu'), cfg)
    x = torch.tensor([[500.0]], dtype=torch.float32)
    w = lookup.compute_numerical_tail_weights(x)
    assert abs(w.item() - 1.0) < 0.02, f"expected ~1.0, got {w.item()}"
    print(f"OK  test_median_value_gets_weight_one  (w = {w.item():.4f})")


def test_tail_value_gets_max_weight():
    """A sample beyond max approaches 1 + alpha."""
    x_num_np = np.arange(1000).astype(np.float32).reshape(-1, 1)
    x_cat_np = np.zeros((1000, 1), dtype=np.int64)
    stats = precompute_tail_statistics(x_num_np, x_cat_np)

    cfg = {'enabled': True, 'alpha': 2.0, 'beta': 2.0,
           'class_balance_gamma': 0.0, 'class_balance_cap': 10.0}
    lookup = TailWeightLookup(stats, torch.device('cpu'), cfg)
    x = torch.tensor([[9999.0]], dtype=torch.float32)
    w = lookup.compute_numerical_tail_weights(x)
    assert abs(w.item() - 3.0) < 0.01, f"expected ~3.0, got {w.item()}"
    print(f"OK  test_tail_value_gets_max_weight     (w = {w.item():.4f})")


def test_walkthrough_example_matches():
    """
    Walkthrough: CapGain F=0.95, alpha=2, beta=2
        w = 1 + 2 * (2|0.95 - 0.5|)^2 = 1 + 2 * 0.9^2 = 2.62
    """
    x_num_np = np.linspace(0, 1, 10000).astype(np.float32).reshape(-1, 1)
    x_cat_np = np.zeros((10000, 1), dtype=np.int64)
    stats = precompute_tail_statistics(x_num_np, x_cat_np)

    cfg = {'enabled': True, 'alpha': 2.0, 'beta': 2.0,
           'class_balance_gamma': 0.0, 'class_balance_cap': 10.0}
    lookup = TailWeightLookup(stats, torch.device('cpu'), cfg)

    x = torch.tensor([[0.95]], dtype=torch.float32)
    w = lookup.compute_numerical_tail_weights(x)
    expected = 1.0 + 2.0 * (2 * abs(0.95 - 0.5)) ** 2
    assert abs(w.item() - expected) < 0.02, \
        f"expected {expected:.3f}, got {w.item():.3f}"
    print(f"OK  test_walkthrough_example_matches    "
          f"(w = {w.item():.4f}, expected {expected:.3f})")


def test_class_balance_weight():
    """class counts [8000, 2000], gamma=0.5:
         class 0 weight = (10000/8000)^0.5 = 1.118
         class 1 weight = (10000/2000)^0.5 = 2.236
    """
    cat_col = np.concatenate([np.zeros(8000), np.ones(2000)]).astype(np.int64)
    x_cat_np = cat_col.reshape(-1, 1)
    x_num_np = np.zeros((10000, 1), dtype=np.float32)
    stats = precompute_tail_statistics(x_num_np, x_cat_np)

    cfg = {'enabled': True, 'alpha': 0.0, 'beta': 1.0,
           'class_balance_gamma': 0.5, 'class_balance_cap': 10.0}
    lookup = TailWeightLookup(stats, torch.device('cpu'), cfg)

    x = torch.tensor([[0], [1]], dtype=torch.long)
    w = lookup.compute_categorical_class_weights(x)
    expected_0 = (10000 / 8000) ** 0.5
    expected_1 = (10000 / 2000) ** 0.5
    assert abs(w[0, 0].item() - expected_0) < 1e-3
    assert abs(w[1, 0].item() - expected_1) < 1e-3
    print(f"OK  test_class_balance_weight           "
          f"(class0 w={w[0, 0].item():.4f} ~{expected_0:.4f}, "
          f"class1 w={w[1, 0].item():.4f} ~{expected_1:.4f})")


def test_class_balance_cap_applied():
    """Ultra-rare class must be capped at `cap`."""
    cat_col = np.concatenate([np.zeros(9999), np.ones(1)]).astype(np.int64)
    x_cat_np = cat_col.reshape(-1, 1)
    x_num_np = np.zeros((10000, 1), dtype=np.float32)
    stats = precompute_tail_statistics(x_num_np, x_cat_np)

    cfg = {'enabled': True, 'alpha': 0.0, 'beta': 1.0,
           'class_balance_gamma': 0.5, 'class_balance_cap': 10.0}
    lookup = TailWeightLookup(stats, torch.device('cpu'), cfg)
    x = torch.tensor([[1]], dtype=torch.long)
    w = lookup.compute_categorical_class_weights(x)
    assert abs(w[0, 0].item() - 10.0) < 1e-4
    print(f"OK  test_class_balance_cap_applied      (w = {w.item():.4f})")


def test_identity_lookup_returns_ones():
    """When disabled, lookups must return plain ones."""
    lookup = IdentityTailWeightLookup()
    x_num = torch.randn(5, 3)
    x_cat = torch.randint(0, 3, size=(5, 2))
    wn = lookup.compute_numerical_tail_weights(x_num)
    wc = lookup.compute_categorical_class_weights(x_cat)
    assert torch.allclose(wn, torch.ones_like(x_num))
    assert torch.allclose(wc, torch.ones_like(x_cat, dtype=torch.float32))
    print("OK  test_identity_lookup_returns_ones")


if __name__ == '__main__':
    test_numerical_tail_weight_shape()
    test_median_value_gets_weight_one()
    test_tail_value_gets_max_weight()
    test_walkthrough_example_matches()
    test_class_balance_weight()
    test_class_balance_cap_applied()
    test_identity_lookup_returns_ones()
    print("\nAll Phase 2 tail_weights tests passed.")
