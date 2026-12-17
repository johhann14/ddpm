#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-11-25 16:08:25
Author: joh
"""


from pytorch_fid.fid_score import calculate_fid_given_paths
import torch


def calculate_fid_offline(
        generated_samples_path,
        stats_path,
        bs: int = 256,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        dims: int = 2048,
        num_workers: int = 4,        
):
    fid = calculate_fid_given_paths(
                paths=[generated_samples_path, stats_path],
                batch_size=bs, 
                device=device, 
                dims=dims,
                num_workers=num_workers
    )

    return float(fid)


