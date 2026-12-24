#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-21 11:11:08
Author: joh
"""
import tempfile
import shutil
import json
import argparse
import os
from pathlib import Path
from typing import Union, Any

import pandas as pd
import numpy as np
import torch

from omegaconf import OmegaConf


import mlflow
from mlflow import MlflowClient
from mlflow.models import infer_signature

from ddpm.serving.mlflow_wrapper import DDPMPyFunc
from ddpm.serving.export import extract_state_dict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REGISTERED_MODEL_NAME = "ddpm-cifar10"
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

def register_from_local_artifact(artifact_dir: Union[str, Path], run_id: str, name: str, registered_model_name: str) -> Any:
    # type exmaple but also default value!!!!!!
    # signature = infer_signature(
    #     pd.DataFrame({"n_samples": [4]}),
    #     np.zeros((4, 32, 32, 3), dtype=np.uint8),
    #     params={"seed": -1}, # ?
    # )
    # signature = infer_signature(
    #     [{"n_samples": 4}],
    #     np.zeros((4, 32, 32, 3), dtype=np.uint8),
    #     params={"seed": -1}, # ?
    # )
    with mlflow.start_run(run_id=run_id):
        info = mlflow.pyfunc.log_model(
            name=name,
            python_model=DDPMPyFunc(),
            artifacts={"model_dir": str(artifact_dir)},
            # signature=signature,
            # mlflow will build the signature from the hints
            pip_requirements=["torch==2.14.1", "omegaconf==2.4.0", "einops==0.8.2"],
            registered_model_name=registered_model_name,
            model_config={"device": "cpu"}, # !!!! need to declare it otherwise when loading, it will not retrive even if i pu model_config in params

        )
    return info.registered_model_version




def register_from_runid(
        run_id: str, 
        checkpoint_prefix: str, 
        weights: str,
        name: str,
        registered_model_name: str
    ) -> str:
    client = MlflowClient()
    ckpt_path = client.download_artifacts(run_id=run_id, path=f"checkpoints/{checkpoint_prefix}_model.pt")
    cfg_path = client.download_artifacts(run_id=run_id, path="config.yaml")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = extract_state_dict(ckpt, weights=weights)
    cfg = OmegaConf.load(cfg_path)

    meta = {
        "mlflow_run_id": run_id,
        "checkpoint": checkpoint_prefix,
        "epoch": ckpt["epoch"],
        "weights": weights,
    }

    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(tmp) / "model_dir"
        model_dir.mkdir()
        torch.save(state_dict, f=model_dir/ "weights.pt")
        shutil.copyfile(src=cfg_path, dst=model_dir / "config.yaml")
        (model_dir / "meta.json").write_text(json.dumps(meta, indent=2))

        version = register_from_local_artifact(
            artifact_dir=model_dir,
            run_id=run_id,
            name=name,
            registered_model_name=registered_model_name,
        )

    for k, v in meta.items():
        client.set_model_version_tag(
            name=registered_model_name, 
            version=version,
            key=k,
            value=str(v)
        )

    return version
if __name__ == "__main__":


    parser = argparse.ArgumentParser(description="Register a model to mlflow linked to a run_id, given a checkpoint prefix and a weight type")
    parser.add_argument("--run_id", type=str, required=True, help="Id of the training run we want to register the model from")
    parser.add_argument("--prefix", type=str, default="best", help="Checkpoint prefix, for the weights: best, latest or 0050, 0100...")
    parser.add_argument("--weights", type=str, default="ema", help="Type of weights to save: ema or raw")
    parser.add_argument("--name", type=str, required=True, help="Name of the model within the exp")
    parser.add_argument("--registered_model_name", type=str, required=True, help="Name of the registered model")
    args = parser.parse_args()

    mlflow.set_tracking_uri(uri=MLFLOW_TRACKING_URI)
    # client = MlflowClient()


    # client.log_artifact(run_id=run_id, local_path="/home/joh/Sync/pro/ddpm/registry/CIFAR10_ddpm/v1/config.yaml")
    version = register_from_runid(
        run_id=args.run_id,
        checkpoint_prefix=args.prefix,
        weights=args.weights,
        name=args.name,
        registered_model_name=args.registered_model_name,
    )

    print(f"New model registered! {args.registered_model_name}")
    print(f"Model Name:{args.name} v{version} | Weights type: {args.weights}, Prefix: {args.prefix}")
    print(f"From run_id: {args.run_id}")
