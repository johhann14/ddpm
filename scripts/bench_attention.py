#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-16 12:12:35
Author: joh
"""

import time
import torch
import torch.nn.functional as F
from ddpm.models.modules import Attend
from ddpm.models.triton_attention import TritonAttention

def triton_attn(q, k, v):
    return TritonAttention.apply(q, k, v, False, q.shape[-1] ** -0.5)




IMPLS = {
    "naive": Attend().cuda(),
    "sdpa": F.scaled_dot_product_attention,
    "triton": triton_attn,
}

def step(f, q, k, v, g, train):
    if train:
        torch.autograd.grad(f(q, k, v), (q, k, v), g)
    else:
        with torch.no_grad():
            f(q, k, v)

def bench(f, *args, warmup=20, iters=100):
    for _ in range(warmup):          # compilation + autotune de Triton
        step(f, *args)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    for _ in range(iters):
        step(f, *args)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1000
    return ms, (torch.cuda.max_memory_allocated() - base) / 2**20

B, H, D = 32, 4, 32
print(f"{'N':>5} {'impl':>7} {'mode':>8} {'ms':>8} {'MiB':>8} {'err max':>9}")
for N in (256, 1024):               
    torch.manual_seed(0)
    new = lambda: torch.randn(B, H, N, D, device="cuda", dtype=torch.float16)
    q, k, v = (new().requires_grad_() for _ in range(3))
    g = new()
    with torch.no_grad():
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
    for name, f in IMPLS.items():
        with torch.no_grad():
            err = (f(q, k, v).float() - ref).abs().max().item()
        for train in (False, True):
            ms, mem = bench(f, q, k, v, g, train)
            print(f"{N:>5} {name:>7} {'fwd+bwd' if train else 'fwd':>8} {ms:>8.3f} {mem:>8.1f} {err:>9.1e}")

