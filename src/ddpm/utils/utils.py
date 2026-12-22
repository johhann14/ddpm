#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-21 18:22:39
Author: joh
"""

import os
from pathlib import Path
from einops import rearrange
import numpy as np
import torch
from PIL import Image
from torchvision.utils import make_grid

def unnormalized(x: torch.Tensor) -> torch.Tensor:
    return (x.clamp(-1, 1) + 1) * 0.5 # [-1, 1] -> [0, 1]

def to_numpy_uint8(x: torch.Tensor) -> torch.Tensor:
    x = (x.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    x = rearrange(x, "... c h w -> ... h w c")
    return x.detach().cpu().numpy()


def save_final_images(
        x: torch.Tensor,
        folder: str,
        start_idx: int,
) -> None:
    os.makedirs(folder, exist_ok=True)

    imgs = unnormalized(x)
    imgs = to_numpy_uint8(x) # numpy B, H, W, C


    for i, img in enumerate(imgs):
        im = Image.fromarray(img)
        im.save(f"{folder}/{start_idx + i:05d}.png")


def make_gif(
        img_lists: torch.Tensor,
        gif_shape: tuple[int, int],
        duration_ms: int,
        hold_final_ms: int,
        output_filename: str,
) -> None:

    rows, cols = gif_shape
    sample_batch_size = rows * cols

    if sample_batch_size < img_lists.shape[1]:
        raise ValueError(f"To few images to fill the grid")

    # make the grid
    L = []
    #[tensor_t0, tensor_t1, ..., ....tensor_t2] and each tensor is B, C, H, W
    for img_t in img_lists:
        img_t = img_t[: sample_batch_size]

        img_t = unnormalized(img_t)

        grid = make_grid(img_t, nrow=rows, normalize=False)

        grid = to_numpy_uint8(grid)

        if grid.shape[-1] == 1:
            grid = grid.squeeze(-1)

        
        L.append(Image.fromarray(grid))

    # make the gif

    # if ddpm sampling, lot of steps -> need to make the gif fast for first timesteps
    cut = int(0.7 * len(L)) # 70% first images (mostly noise) will be fast and the rest slow

    frames = L[:cut:100] + L[cut::5]
    # add last images 
    if frames[-1] is not L[-1]:
        frames.append(L[-1])

    # n_frames: t_s, t_s .... and last image last hold_final_ms
    duration_list = [duration_ms] * (len(frames) -1) + [hold_final_ms]

    frames[0].save(
        output_filename,
        save_all=True,
        append_images=frames[1:],
        duration=duration_list,
        loop=0,
    )



if __name__ == "__main__":
    B = 16
    C = 3
    H = 32
    W = 32
    T = 1000
    x = torch.rand((T, B, C, H, W))

    make_gif(
        img_lists=x,
        gif_shape=(4,4),
        duration_ms=50,
        hold_final_ms=3000,
        output_filename="test.gif"
    )
