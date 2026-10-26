"""Testes da amostragem por seed e dos datasets (sem download)."""

import numpy as np
import pytest
import torch

from tlsel.data import (
    build_loaders, build_splits, per_class_split_indices, stratified_fraction_indices,
)

# Rótulos sintéticos no formato do Flowers102 (treino + validação oficiais: 20 por classe).
FLOWERS_LABELS = np.repeat(np.arange(102), 20)
# Rótulos desbalanceados no formato do BloodMNIST.
BLOOD_LABELS = np.repeat(np.arange(8), [852, 2181, 1085, 2026, 849, 993, 2330, 1643])


def test_per_class_split_deterministic_and_seed_dependent():
    a = per_class_split_indices(FLOWERS_LABELS, 0, 10, 10)
    b = per_class_split_indices(FLOWERS_LABELS, 0, 10, 10)
    c = per_class_split_indices(FLOWERS_LABELS, 1, 10, 10)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], c[0])


def test_k5_subset_of_k10_and_same_val():
    for seed in range(5):
        tr10, val10 = per_class_split_indices(FLOWERS_LABELS, seed, 10, 10)
        tr5, val5 = per_class_split_indices(FLOWERS_LABELS, seed, 10, 5)
        assert set(tr5) <= set(tr10)
        assert np.array_equal(val5, val10)
        assert len(tr10) == 1020 and len(tr5) == 510 and len(val10) == 1020
        assert np.all(np.bincount(FLOWERS_LABELS[tr5]) == 5)
        assert np.all(np.bincount(FLOWERS_LABELS[val10]) == 10)


def test_train_val_disjoint():
    tr, val = per_class_split_indices(FLOWERS_LABELS, 3, 10, 10)
    assert not set(tr) & set(val)
    assert len(set(tr) | set(val)) == len(FLOWERS_LABELS)


def test_stratified_fraction():
    a = stratified_fraction_indices(BLOOD_LABELS, 0.1, 0)
    b = stratified_fraction_indices(BLOOD_LABELS, 0.1, 0)
    c = stratified_fraction_indices(BLOOD_LABELS, 0.1, 1)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert len(np.unique(a)) == len(a)
    full = np.bincount(BLOOD_LABELS) / len(BLOOD_LABELS)
    sub = np.bincount(BLOOD_LABELS[a], minlength=8) / len(a)
    assert np.abs(full - sub).max() < 0.005
    assert abs(len(a) - 0.1 * len(BLOOD_LABELS)) <= 8


def test_fraction_one_returns_everything():
    idx = stratified_fraction_indices(BLOOD_LABELS, 1.0, 7)
    assert np.array_equal(idx, np.arange(len(BLOOD_LABELS)))


def test_invalid_fraction():
    with pytest.raises(ValueError):
        stratified_fraction_indices(BLOOD_LABELS, 0.0, 0)


def test_fake_splits_test_fixed_across_seeds(small_cfg):
    s0 = build_splits("fake", "tiny", 0, small_cfg)
    s1 = build_splits("fake", "tiny", 1, small_cfg)
    assert np.array_equal(s0.test_labels, s1.test_labels)
    assert np.array_equal(s0.test.indices, s1.test.indices)
    assert torch.equal(s0.test[0][0], s1.test[0][0])
    assert not np.array_equal(s0.train.indices, s1.train.indices)
    assert len(s0.train) == 24 and len(s0.val) == 16 and len(s0.test) == 16


def test_fake_images_shape_and_normalization(small_cfg):
    splits = build_splits("fake", "tiny", 0, small_cfg)
    x, y = splits.val[0]
    assert x.shape == (3, 64, 64)
    assert x.dtype == torch.float32
    assert isinstance(y, int)
    assert x.min() < 0  # normalizado com média e desvio do ImageNet


def test_loader_order_deterministic(small_cfg):
    def first_labels(seed):
        loaders = build_loaders(build_splits("fake", "tiny", seed, small_cfg), 8, seed)
        return next(iter(loaders["train"]))[1]

    assert torch.equal(first_labels(0), first_labels(0))
