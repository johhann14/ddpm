#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-10-13 22:08:17
Author: joh
"""

import pytest
import torch

from ddpm.models.modules import AttentionFiLMResUNet, Attend_sdpa, Attention


@pytest.mark.parametrize(
        "resolutions, expected",
        [((16,) , [16, 4, 16]),
        ((), [4]),
        ((32, 16, 8, 4), [32, 16, 8, 4, 4, 4, 8, 16, 32]),
])
def test_attention_placement(resolutions, expected):

    unet = AttentionFiLMResUNet(
        in_channels=3,
        out_channels=3,
        initial_channels=64,
        base_channels=64, 
        dim_mults=(1, 2, 4, 8),
        groups=8,
        attention_cl=Attend_sdpa,
        attention_resolutions=resolutions
    )

    seen = []

    for module in unet.modules():
        if isinstance(module, Attention):
            module.register_forward_hook(lambda mod, inp, out: seen.append(inp[0].shape[-1]))

    with torch.no_grad():
        unet(torch.randn(2, 3, 32, 32), torch.tensor([0, 999]))

    assert seen == expected


