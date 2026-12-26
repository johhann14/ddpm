#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-10-20 17:58:27
Author: joh
"""

import torch.nn as nn
import torch 
from omegaconf import OmegaConf
from einops import rearrange
from torchvision.utils import make_grid, save_image
from PIL import Image
from typing import Union
import os
import argparse
from tqdm import tqdm
import random
import numpy as np

from ddpm.models.models import DiffusionModel
from ddpm.models.modules import AttendSDPA, AttendFlashTriton, Attend
from ddpm.utils.utils import unnormalized, to_numpy_uint8, save_final_images
from ddpm.config import ModelConfig, load_dict_from_yaml


def set_seed(seed: int, deterministic: bool = False) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)




class InferenceEngine():

    def __init__(
            self,
            model: DiffusionModel,
            cfg: ModelConfig,
            device: str,
    ):
        self.model = model
        self.device = device
        self.timesteps = cfg.model.diffusion_steps
        self.cfg: ModelConfig = cfg

    @classmethod
    def from_run(
            cls,
            run_folder, 
            mode,
            device,
            weights="ema"
    ):
        checkpoint_file = f'{run_folder}/checkpoints/{mode}_model.pt'
        checkpoint = torch.load(f=checkpoint_file, weights_only=False, map_location=device)

        cfg_file = f'{run_folder}/config.yaml'
        cfg = OmegaConf.load(cfg_file)
        dict_cfg = load_dict_from_yaml(cfg_file)
        model_cfg = ModelConfig.model_validate(dict_cfg["model"])
        # ema or raw

        if weights == "ema":
            ema_state_dict = checkpoint['ema_state_dict']
            model_state_dict = {k.removeprefix("module."): v for k,v in ema_state_dict.items() if k != "n_averaged"}

        else:
            model_state_dict = checkpoint['model_state_dict']
        

       
        model = DiffusionModel(
                    diffusion_steps=model_cfg.diffusion_steps, 
                    in_channels=model_cfg.in_channels, 
                    in_size=model_cfg.in_size,
                    attend_kind=model_cfg.attend_kind,
                    attention_res=model_cfg.attention_res,
        )
        # print(f"Model_state_dict de bug : {model_state_dict.keys()}")
        model.load_state_dict(state_dict=model_state_dict, strict=True)

        model.to(device)
        return cls(model, cfg, device)
        # print(f"Model init!")


    @classmethod
    def from_artifact(cls, artifact_path, device):
        cfg_file = f"{artifact_path}/config.yaml"
        cfg = OmegaConf.load(cfg_file)
        dict_cfg = load_dict_from_yaml(cfg_file)
        model_cfg = ModelConfig.model_validate(dict_cfg["model"])
        ckpt_file = f"{artifact_path}/weights.pt"

        model_state_dict = torch.load(f=ckpt_file, weights_only=True, map_location=device)
        model = DiffusionModel(
                            diffusion_steps=model_cfg.diffusion_steps, 
                            in_channels=model_cfg.in_channels, 
                            in_size=model_cfg.in_size,
                            attend_kind=model_cfg.attend_kind,
                            attention_res=model_cfg.attention_res,
                )
        model.load_state_dict(state_dict=model_state_dict, strict=True)

        model.to(device)

        return cls(model, cfg, device)

    @property
    def shape(self) -> tuple[int, int, int]:
        H, W = tuple(self.cfg.in_size)
        C = self.cfg.in_channels
        return (C, H, W)



    # @torch.no_grad()
    @torch.inference_mode()
    def sample(
            self,
            shape,
            return_all_timesteps,
            progress: bool = True,
            seed: int | None = None,
    ):
        # print(f"Sampling....")
        self.model.eval()
        gen = None

        if seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(seed)

        x = torch.randn(shape, device=self.device, generator=gen)

        img_list = [x.cpu()] if return_all_timesteps else None

        pbar = tqdm(
            iterable=reversed(range(0, self.timesteps)),
            total=self.timesteps,
            disable=not progress,
        )
        for t in pbar:
            # print(f"Timesteps: {t}")
            x = self.model.sampling(x, t, gen)
            if return_all_timesteps:
                img_list.append(x.cpu())

        if return_all_timesteps:
            return torch.stack(img_list, dim=0)
        return x


    
    def generate_to_folder(
            self,
            n_samples: int = 50000,
            bs: int = 256,
            out_dir: str | None = None,

    ):
        out_dir = out_dir or f'{self.run_folder}/samples/fid_{self.mode}_{self.weights}'
        os.makedirs(out_dir, exist_ok=True)

        C = self.cfg.in_channels
        H, W = tuple(self.cfg.in_size)

        for start in tqdm(range(0, n_samples, bs), desc=f"Generating {n_samples}"):
            # 0, 256, 512, .... 49920 
            b = min(bs, n_samples - start)

            if os.path.exists(f'{out_dir}/{start + b - 1:05d}.png'):
                continue
            x = self.sample(shape=(b, C, H, W), return_all_timesteps=False, progress=False)
            save_final_images(x, folder=out_dir, start_idx=start)




