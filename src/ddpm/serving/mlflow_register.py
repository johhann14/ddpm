#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-21 11:11:08
Author: joh
"""

import mlflow
from mlflow import MlflowClient
from pathlib import Path
from typing import Union, Any
from ddpm.serving.mlflow_wrapper import DDPMPyFunc
from ddpm.serving.export import extract_state_dict
from mlflow.models import infer_signature
import pandas as pd
import numpy as np
import torch
from omegaconf import OmegaConf
import tempfile
import shutil
import json

PROJECT_ROOT = Path(__file__).resolve().parents[3]
NAME = "ddpm-cifar10"
# def mlflow_setup(run_id: int) -> None:
#     mlflow.set_tracking_uri(uri=f"sqlite:///{PROJECT_ROOT}/mlflow.db")
#     mlflow.start_run(run_id=run_id)

def register_from_local_artifact(artifact_dir: Union[str, Path], run_id: str) -> Any:
    # type exmaple but also default value!!!!!!
    signature = infer_signature(
        pd.DataFrame({"n_samples": [4]}),
        np.zeros((4, 32, 32, 3), dtype=np.uint8),
        params={"seed": -1}, # ?
    )
    with mlflow.start_run(run_id=run_id):
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=DDPMPyFunc(),
            artifacts={"model_dir": str(artifact_dir)},
            signature=signature,
            pip_requirements=["torch==2.14.1", "omegaconf==2.4.0", "einops==0.8.2"],
            registered_model_name=NAME,
            model_config={"device": "cpu"}, # !!!! need to declare it otherwise when loading, it will not retrive even if i pu model_config in params

        )
    return info.registered_model_version




def register_from_runid(run_id: str, checkpoint_prefix: str, weights: str) -> str:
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
            run_id=run_id
        )

    for k, v in meta.items():
        client.set_model_version_tag(
            name=NAME, 
            version=version,
            key=k,
            value=str(v)
        )

    return version
if __name__ == "__main__":
    mlflow.set_tracking_uri(uri=f"sqlite:///{PROJECT_ROOT}/mlflow.db")
    run_id = "6d7ad21a5ce74be1a4be58873d8fcfe2"
    client = MlflowClient()
    # client.arti
    # client.log_artifact(run_id=run_id, local_path="/home/joh/Sync/pro/ddpm/registry/CIFAR10_ddpm/v1/config.yaml")
    version = register_from_runid(
        run_id=run_id,
        checkpoint_prefix="best",
        weights="ema"
    )

    # print(f"version: {version}")