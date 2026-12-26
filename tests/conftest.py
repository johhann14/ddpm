#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-10-14 23:15:12
Author: joh
"""

import torch 
import pytest
from omegaconf import OmegaConf
from ddpm.models.models import DiffusionModel
from types import SimpleNamespace
import numpy as np
from ddpm.serving import app as app_module
from ddpm.serving.app import load_from_mlflow
from ddpm.serving import predictor
from pathlib import Path
from typing import List

from fastapi.testclient import TestClient

from ddpm.serving.mlflow_wrapper import DDPMInput
@pytest.fixture
def diffusion_model():
    return DiffusionModel(diffusion_steps=1000, in_channels=3, in_size=(32,32))


@pytest.fixture
def config():
    cfg = OmegaConf.load("/home/joh/Sync/pro/ddpm/configs/base_config.yaml")
    return cfg

@pytest.fixture
def data_config(config):
    return config.data



class FakeModel:

    def __init__(self):
        self.calls = []

    def predict(self, model_input: List[DDPMInput], params=None):
        self.calls.append((model_input, params))
        model_input = model_input[0]
        n = int(model_input.n_samples)
        return np.full((n, 32, 32, 3), 128, dtype=np.uint8)




@pytest.fixture
def client(monkeypatch):
    mv = SimpleNamespace(name="fake", version=1, run_id="abc123", tags={"weights": "ema", "epoch":"233"})
    # monkeypatch.setattr(app_module, "DDPMPredictor", FakePredictor)
    monkeypatch.setattr(app_module, "load_from_mlflow", lambda: (FakeModel(), mv))
    with TestClient(app_module.app) as c:
        yield c

