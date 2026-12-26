#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-22 10:23:31
Author: joh
"""
import pytest
import torch
import tempfile
import os
from pathlib import Path
from ddpm.utils.utils import save_final_images

def test_save_final_images():
    B = 16
    C = 3
    H = 32
    W = 32
    x = torch.rand((B, C, H, W))
    start_idx=0
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "samples"
        folder.mkdir()
        save_final_images(x, folder=folder, start_idx=0)
        file_list = os.listdir(folder)
        expected = [f"{start_idx + i:05d}.png" for i in range(B)]
        file_list = sorted(file_list)
        assert file_list == expected

        for name in expected:
            assert (folder / name).exists()