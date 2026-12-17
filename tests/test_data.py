#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-10-15 18:10:28
Author: joh
"""

import pytest

from ddpm.data.dataset import DatasetWrapper
from ddpm.data.dataloader import get_loaders


def test_dataset_init(data_config):
    dataset = DatasetWrapper(
        dataset_name=data_config.dataset_name,
        train_bool=True,
    )

    assert dataset is not None
    assert len(dataset) != 0
    assert iter(dataset) is not None


@pytest.mark.parametrize("max_samples", [50, None])
def test_get_loaders(data_config, max_samples):
    tr_loader, val_loader = get_loaders(
                                dataset_name=data_config.dataset_name,
                                batch_size=data_config.batch_size,
                                num_workers=data_config.num_workers,
                                seed=data_config.seed,
                                max_samples=max_samples,
    )
    assert len(tr_loader.dataset) == (max_samples or 50000)
    assert len(val_loader.dataset) == (max_samples or 10000)

    assert iter(tr_loader) is not None
    x = next(iter(tr_loader))
    assert x.shape == (data_config.batch_size, 3, 32, 32)
    assert x.min() >=-1 and x.max() <= 1
    assert x.min() < 0


