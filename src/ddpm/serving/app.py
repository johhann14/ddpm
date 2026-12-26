#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-18 19:43:18
Author: joh
"""
import base64
import io
import pandas as pd
import os
import time
from pathlib import Path
from PIL import Image
from loguru import logger

import numpy as np

import mlflow
from mlflow import MlflowClient
from mlflow.pyfunc import PythonModel

from contextlib import asynccontextmanager
import threading

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from pydantic import Field
from ddpm.serving.mlflow_wrapper import DDPMInput

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_URI = os.environ.get("MODEL_URI", "ddpm-cifar10@test")
REGISTRY_ROOT = Path(os.environ.get("REGISTRY_ROOT","registry")) 
DEVICE = os.environ.get("DEVICE", "cuda")
MAX_SAMPLES = int(os.environ.get("MAX_SAMPLES", "16"))
MLFLOW_TRACKING_URI = os.environ.get('MLFLOW_TRACKING_URI', f"sqlite:///{PROJECT_ROOT}///mlflow.db")
MODEL_NAME = os.environ.get("MODEL_NAME", "ddpm-cifar10")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "test")

print(f"MLFLOW_TRACKING_URI: {MLFLOW_TRACKING_URI}",flush=True)

class ModelInfo(BaseModel): 
    name: str
    version: int
    run_id: str
    tags: dict[str, str]


class GenerateRequest(BaseModel):
    n_samples: int = Field(default=4, le=MAX_SAMPLES, ge=1, description="number of images to generate")
    seed: int | None = Field(default=None,  ge=0, description="same seed to get same images")


class GenerateResponse(BaseModel):
    model_version: int
    seed: int | None
    duration_s: float
    images: list[str]


def ndarry_to_base64(inp: np.ndarray):
    img = Image.fromarray(inp)
    buffer =    io.BytesIO() # object to have file in memory and keep info about shape, type of the data
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()



def load_from_mlflow():

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mv = MlflowClient().get_model_version_by_alias(name=MODEL_NAME, alias=MODEL_ALIAS)
    model = mlflow.pyfunc.load_model(
        model_uri=f"models:/{MODEL_NAME}/{mv.version}",
        model_config={"device": DEVICE}
    )

    return model, mv


@asynccontextmanager
async def lifespan(app: FastAPI):
    model, mv = load_from_mlflow()
    app.state.model =  model
    app.state.model_version = mv
    app.state.gpu_lock = threading.Lock()
    logger.info(f"Model ready! {mv.name} v{mv.version} on {DEVICE}")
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
        "model_loaded": hasattr(request.app.state, "model")
    }
    return d


@app.get("/model-info", response_model=ModelInfo)
def model_info(request: Request):
    mv = request.app.state.model_version
    return ModelInfo(
        name=mv.name,
        version=int(mv.version),
        run_id = mv.run_id, tags=mv.tags
    )

@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest, request: Request):
    ddpm_input = DDPMInput(n_samples=req.n_samples, seed=req.seed)
    print(f"DEVICE : {DEVICE}")
    model: PythonModel = request.app.state.model
    t0 = time.perf_counter()
    try:
        with request.app.state.gpu_lock:
            # model is a PyModel, predict expects a dataframe as model_inputs
            images = model.predict([ddpm_input])
    
    except Exception as e:
        logger.exception(f"Error during generation")
        raise HTTPException(status_code=500, detail=str(e))

    duration = time.perf_counter() - t0
    mv = request.app.state.model_version
    logger.info(f"generate n_samples={req.n_samples} seed={req.seed}, v={mv.version} duration :{duration:.2f}s")

    s = [ndarry_to_base64(img) for img in images]
    return GenerateResponse(
                model_version=mv.version,
                seed=req.seed,
                duration_s=duration,
                images=s
    )