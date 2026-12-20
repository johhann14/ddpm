#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-20 10:11:24
Author: joh
"""

import pytest
from ddpm.serving import app as app_module


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] == True


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200

    assert r.json()["meta"]["name"] == "fake"
    assert r.json()["meta"]["version"] == "v1"



def test_generate_returns_valid_png(client):
    from PIL import Image
    import io
    import base64
    request = {
        "n_samples": 3,
        "seed": 0,
    }
    r = client.post("/generate", json=request)
    data = r.json()
    # data should be a dict
    #  class GenerateResponse(BaseModel):
    # model_version: int
    # seed: int | None
    # duration_s: float
    # images: list[str] 
    images = data["images"]


    # numpy -> img -> buffer -> encoded -> str
    # str -> decoded_str -> buffer -> img
    assert r.status_code == 200
    for s in images:
        img = Image.open(io.BytesIO(base64.b64decode(s)))
        assert img.size == (32, 32)
        assert img.format == "PNG"



# class GenerateRequest(BaseModel):
#     n_samples: int = Field(default=4, le=MAX_SAMPLES, ge=1, description="number of images to generate")
#     seed: int | None = Field(default=None, description="same seed to get same images")

#pydantic should rejects invalid inputs before any predictors calls
@pytest.mark.parametrize("n_samples", [0, -1, app_module.MAX_SAMPLES +1, "abc"])
def test_generate_rejects_invalid_n_samples(client, n_samples):
    r = client.post("/generate", json={"n_samples": n_samples, "seed": 0})
    assert r.status_code == 422
    assert client.app.state.predictor.calls == [] # dont even call the predict methods of the model