#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-11-25 15:49:08
Author: joh
"""

from torchvision.datasets import CIFAR10
from pathlib import Path
import os
from tqdm import tqdm

if __name__ == "__main__":

    data_dir = Path(__file__).parents[3] / "data" 
    out = data_dir / "cifar10_train_png"
    os.makedirs(out)

    ds = CIFAR10(root="data", train=True, download=True)


    pbar = tqdm(
        iterable=enumerate(ds),
        total=len(ds),
        desc="Export CIFAR10 train to png"
    )
    for i, (img, _) in pbar:
        img.save(f"{out}/{i:05d}.png")

