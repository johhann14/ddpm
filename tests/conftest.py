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

import numpy as np
from ddpm.serving import app as app_module
from ddpm.serving import predictor
from pathlib import Path

from fastapi.testclient import TestClient
@pytest.fixture
def diffusion_model():
    return DiffusionModel(T=1000, in_channels=3, in_size=(32,32))


@pytest.fixture
def config():
    cfg = OmegaConf.load("/home/joh/Sync/pro/ddpm/configs/base_config.yaml")
    return cfg

@pytest.fixture
def data_config(config):
    return config.data


class FakePredictor:
    def load(self, artifact_path, device):
        self.meta = {
            "name": "fake",
            "version": "v1"
        }
        self.calls = []

    def predict(self, inputs, params):
        self.calls.append((inputs, params))
        return np.full((inputs["n_samples"], 32, 32, 3), 128, dtype=np.uint8)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "DDPMPredictor", FakePredictor)
    monkeypatch.setattr(app_module, "resolve", lambda uri, root: Path("fake/v1"))

    with TestClient(app_module.app) as c:
        yield c

