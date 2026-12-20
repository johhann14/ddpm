#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-18 19:43:18
Author: joh
"""
from fastapi import FastAPI, HTTPException, Request
import os
from ddpm.serving.registry import resolve
from pathlib import Path
from contextlib import asynccontextmanager
from loguru import logger
import threading
from ddpm.serving.predictor import DDPMPredictor, Predictor
# from pydantic_settings import BaseSettings
from pydantic import BaseModel
from dataclasses import field, dataclass
from pydantic import Field
import time
import numpy as np

from PIL import Image
import base64
import io


MODEL_URI = os.environ.get("MODEL_URI", "ddpm-cifar10@test")
REGISTRY_ROOT = Path(os.environ.get("REGISTRY_ROOT","registry")) 
DEVICE = os.environ.get("DEVICE", "cuda")
MAX_SAMPLES = int(os.environ.get("MAX_SAMPLES", "16"))

class ModelInfo(BaseModel):
    uri: str
    path: str
    meta: dict


class GenerateRequest(BaseModel):
    n_samples: int = Field(default=4, le=MAX_SAMPLES, ge=1, description="number of images to generate")
    seed: int | None = Field(default=None, description="same seed to get same images")


class GenerateResponse(BaseModel):
    model_version: int
    seed: int | None
    duration_s: float
    images: list[str]


# class Settings(BaseSettings):
#     model_uri:str



def ndarry_to_base64(inp: np.ndarray):
    img = Image.fromarray(inp)
    # buffer = np.ascontiguousarray
    buffer = io.BytesIO() # object to have file in memory and keep info about shape, type of the data
    # s = base64.b64encode(buffer.tobytes()).decode("ascii")
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()



@asynccontextmanager
async def lifespan(app: FastAPI):
    # every thing before yield will happen before serv launch, and whats after will hapen after the serv closed
    predictor = DDPMPredictor()
    path = resolve(MODEL_URI, root=REGISTRY_ROOT)
    predictor.load(artifact_path=path, device=DEVICE)
    app.state.predictor = predictor
    app.state.model_path = path
    app.state.gpu_lock = threading.Lock()
    logger.info(f"Predictor ready! {predictor.meta['name']} {predictor.meta['version']}")
    yield

    logger.info(f"Server closed")



app = FastAPI(lifespan=lifespan)




@app.get("/")
def read_root():
    return {"Hello: Word"}


@app.get("/health")
def health(request: Request):
    d = {
        "status": "ok",
        "model_loaded": hasattr(request.app.state, "predictor")
    }
    return d

@app.get("/items/{item_id}")
def read_item(item_id: int, q: str | None = None):
    return {"item_id": item_id, "q": q}



@app.get("/model-info", response_model=ModelInfo)
def model_info(request: Request):
    model_path = request.app.state.model_path
    meta = request.app.state.predictor.meta

    return ModelInfo(
        uri=MODEL_URI,
        path = str(model_path),
        meta=meta
    )


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest, request: Request):
    print(f"DEVICE : {DEVICE}")
    predictor: Predictor = request.app.state.predictor
    t0 = time.perf_counter()
    try:
        with request.app.state.gpu_lock:
            inputs = {
                "n_samples": req.n_samples,
            }
            params = {
                "seed": req.seed,
            }
            images = predictor.predict(inputs=inputs, params=params)

    except Exception as e:
        logger.exception(f"Error during generation")
        raise HTTPException(status_code=500, detail=str(e))


    duration = time.perf_counter() - t0

    logger.info(f"generate n_samples={req.n_samples} seed={req.seed}, v={predictor.meta['version']} duration :{duration:.2f}s")


    s = [ndarry_to_base64(img) for img in images]
    version = int(predictor.meta["version"][1:])
    return GenerateResponse(
        model_version=version,
        seed=req.seed,
        duration_s=duration,
        images=s
    )