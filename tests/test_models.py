#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-10-13 22:09:34
Author: joh
"""

import torch
import pytest
from ddpm.models.models import DiffusionModel, AttentionFiLMResUNet
from ddpm.models.modules import Attend_sdpa, Attend, Attend_flashTriton

@pytest.fixture
def unet():
    return AttentionFiLMResUNet(
        in_channels=3,
        out_channels=3,
        initial_channels=64, base_channels=64
    )


@pytest.fixture
def diffusion_model():
    return DiffusionModel(T=1000, in_channels=3, in_size=(32,32), attention_cl=Attend_sdpa, attention_resolutions=[16])


def test_unet_output_shape(unet):
    x = torch.randn(5, 3, 32, 32)
    assert unet(x, torch.tensor([0, 120, 340, 439, 999])).shape == x.shape

@pytest.mark.parametrize("n", [16, 64, 256])
def test_sdpa_matches_naive(n):
    q, k, v = (torch.randn(5, 4, n, 32) for _ in range(3))
    torch.testing.assert_close(Attend_sdpa()(q, k, v), Attend()(q, k, v), atol=1e-5, rtol=1e-4)


def test_init_DiffusionModel(diffusion_model):
    m = diffusion_model
    assert m.betas.shape[0] == m.T
    assert m.alphas.shape[0] == m.T
    assert m.alphas_prod.shape[0] == m.T


def test_forward_DiffusionModel(diffusion_model):
    x = torch.randn(size=(16, 3, 32, 32))

    loss = diffusion_model(x)
    assert loss.shape == ()



def test_sampling_DiffusionModel(diffusion_model):
    x = torch.randn(size=(16, 3, 32, 32))
    for t in [1, diffusion_model.T // 2, diffusion_model.T - 1]:
        x_denoised = diffusion_model.sampling(x, t)

        assert x_denoised.shape == x.shape



def test_all_params_receive_grad(unet):
    x = torch.randn(5, 3, 32, 32)
    unet(x, torch.tensor([29, 242, 500, 832, 999])).pow(2).mean().backward()
    dead = [n for n,p in unet.named_parameters() if p.grad is None]
    assert not dead, f'Params never trained: {dead}'