#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-18 18:41:01
Author: joh
"""
import hashlib
from pathlib import Path
import os
import torch
import shutil
import json
import platform
from datetime import datetime, timezone
from omegaconf import DictConfig, OmegaConf

REGISTRY_PATH = Path(__file__).parents[3] / "registry"
META_FORMAT_VERSION = 1



def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()

def read_run_info(run_dir: Path) -> dict:
    info_path = run_dir / "info.json"
    if not info_path.exists():
        return {}
    return json.loads(info_path.read_text())

def build_meta(
    *,
    name: str,
    version: int,
    run_dir: Path,
    checkpoint_prefix: str,             
    ckpt: dict,                  
    weights: str,               
    weights_path: Path,         
    cfg: DictConfig,
    eval_results: dict | None = None,
) -> dict:
    info = read_run_info(run_dir)

    return {
        "format_version": META_FORMAT_VERSION,

        "name": name,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),

        "source": {
            "run_dir": str(run_dir),
            "run_name": run_dir.name,
            "checkpoint": checkpoint_prefix,
            "epoch": ckpt.get("epoch"),                  
            "weights": weights,
            "git_sha": info.get("git_sha"),              # none for older runs where no git sha tracking
            "mlflow_run_id": info.get("mlflow_run_id"),
        },

        "model": {
            "n_parameters": info.get("n_parameters"),
            "diffusion_steps": int(cfg.model.diffusion_steps),
            "in_channels": int(cfg.model.in_channels),
            "in_size": list(cfg.model.in_size),
        },

        "eval": eval_results, #none if fid not calculates

        "files": {
            weights_path.name: {
                "sha256": sha256_file(weights_path),
                "size_bytes": weights_path.stat().st_size,
            },
        },

        "env": {
            "torch": torch.__version__,
            "python": platform.python_version(),
        },
    }
def write_meta(meta: dict, out_dir: Path) -> Path:

    path = out_dir / "meta.json"
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return path


def extract_state_dict(ckpt: dict, weights: str) -> dict:
    if weights == "ema":
        state_dict = ckpt["ema_state_dict"]
        state_dict = {k.removeprefix("module."): v for k,v in state_dict.items() if k!= "n_averaged"}

    elif weights == "raw":
        state_dict = ckpt["model_state_dict"]

    else:
        raise ValueError(f"weights should be 'ema' or 'raw, received: {weights}")

    return state_dict


def register(run_dir: str, checkpoint_prefix: str, weights: str, name: str, version: str) -> None:
    artifact_path = REGISTRY_PATH / name / version 
    tmp_dir = REGISTRY_PATH / name / f"version_tmp"
    print(f"artifact_path:{artifact_path}")
    os.makedirs(tmp_dir, exist_ok=True)
    run_dir = Path(run_dir)
    cfg = OmegaConf.load(f"{run_dir}/config.yaml")

    ckpt_file = f"{run_dir}/checkpoints/{checkpoint_prefix}_model.pt"

    ckpt = torch.load(ckpt_file, map_location='cpu', weights_only=True)
    state_dict = extract_state_dict(ckpt, weights)

    weights_path = tmp_dir / "weights.pt"
    torch.save(state_dict, weights_path)

    p = shutil.copyfile(src=f'{run_dir}/config.yaml', dst=f"{tmp_dir}/config.yaml")

    meta = build_meta(
            name=name,
            version=version,
            run_dir=run_dir,
            checkpoint_prefix=checkpoint_prefix,
            ckpt = ckpt,
            weights=weights,
            weights_path=weights_path,
            cfg=cfg,
    )

    write_meta(meta=meta, out_dir=tmp_dir)


    tmp_dir.rename(artifact_path)




if __name__ == "__main__":


    run_dir = "/home/joh/Sync/pro/ddpm/experiments/CIFAR10/baseline_bs128_20261216-173252"
    checkpoint_prefix = "latest"
    weights = "raw"
    name = "ddpm-cifar10"
    version= "v5"
    register(run_dir, checkpoint_prefix, weights, name, version)

