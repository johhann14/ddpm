#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-24 14:01:20
Author: joh
"""

from pydantic import BaseModel
from typing import Tuple, List, Union
from pathlib import Path
from omegaconf import OmegaConf



class Config(BaseModel):
    name: str
    description: str
    seed: int
    tags: List[str] | List[None] | None

class DataConfig(BaseModel):
    dataset_name: str
    img_size: Tuple[int, int]
    num_channels: int
    num_workers: int
    max_samples: Union[int, None]
    seed: int
    batch_size: int

class ModelConfig(BaseModel):
    diffusion_steps: int
    in_channels: int
    in_size: Tuple[int, int]
    initial_channels: int
    base_channels: int
    dim_mults: Tuple[int, int, int, int]
    groups: int
    attend_kind: str
    attention_res: Tuple[int, ...]
    dropout: float


class TrainConfig(BaseModel):
    batch_size: int
    lr: float
    adam_betas: Tuple[float, float]
    num_epochs: int
    device: str


class LoggerConfig(BaseModel):
    logging: bool
    use_mlflow: bool
    dataset_name: str
    run_name: str


def load_dict_from_yaml(path: Union[str, Path]) -> None:
    cfg = OmegaConf.load(path)
    dict_cfg = OmegaConf.to_container(cfg, resolve=True)
    return dict_cfg


if __name__ == "__main__":
    path = "/home/joh/Sync/pro/ddpm/configs/test.yaml"


    dict_cfg = load_dict_from_yaml(path)
    print(dict_cfg["model"])
    
    ####

    ####

    experiment_cfg = Config.model_validate(dict_cfg["experiment"])
    data_cfg = DataConfig.model_validate(dict_cfg["data"])
    train_cfg = TrainConfig.model_validate(dict_cfg["training"])
    model_cfg = ModelConfig.model_validate(dict_cfg["model"])
    logger_cfg = LoggerConfig.model_validate(dict_cfg["logger"])
    print(f"ok")