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
from ddpm.models.modules import Attend_sdpa, Attend_flashTriton, Attend

ATTENTION_CLASSES = {
        "sdpa": Attend_sdpa,
        "naive": Attend,
        "flashTriton": Attend_flashTriton,
    }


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
            model,
            cfg,
            device,
    ):
        self.model = model
        self.device = device
        self.timesteps = cfg.model.diffusion_steps
        self.cfg = cfg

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
        model_cfg = cfg.model
        # ema or raw

        if weights == "ema":
            ema_state_dict = checkpoint['ema_state_dict']
            model_state_dict = {k.removeprefix("module."): v for k,v in ema_state_dict.items() if k != "n_averaged"}

        else:
            model_state_dict = checkpoint['model_state_dict']
        

       
        model = DiffusionModel(
                    T=model_cfg.diffusion_steps, 
                    in_channels=model_cfg.in_channels, 
                    in_size=tuple(model_cfg.in_size),
                    attention_cl=ATTENTION_CLASSES[model_cfg.attention_cl],
                    attention_resolutions=tuple(model_cfg.attention_resolutions)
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

        ckpt_file = f"{artifact_path}/weights.pt"

        model_state_dict = torch.load(f=ckpt_file, weights_only=True, map_location=device)
        model = DiffusionModel(
            T=cfg.model.diffusion_steps,
            in_channels=cfg.model.in_channels,
            in_size=tuple(cfg.model.in_size),
            attention_cl=ATTENTION_CLASSES[cfg.model.attention_cl],
            attention_resolutions=tuple(cfg.model.attention_resolutions)
        )
        model.load_state_dict(state_dict=model_state_dict, strict=True)

        model.to(device)

        return cls(model, cfg, device)

    @staticmethod
    def to_img(x: torch.Tensor) -> torch.Tensor:
        return (x.clamp(-1, 1) + 1) / 2 # [-1, 1] -> [0, 1]

    @property
    def shape(self) -> tuple[int, int, int]:
        H, W = tuple(self.cfg.model.in_size)
        C = self.cfg.model.in_channels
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


    def save_final_images(
            self,
            x: torch.Tensor,
            start_idx: int = 0, 
            folder: str | None = None,
    ):
        final_images_folder = folder or f'{self.run_folder}/samples/final_images'
        os.makedirs(final_images_folder, exist_ok=True)

        imgs = self.to_img(x.detach())
        for i, img in enumerate(imgs):
            save_image(img, f"{final_images_folder}/{start_idx + i:05d}.png")

        # save_image(imgs, f'{self.run_folder}/samples/grid.png', nrow=4, padding=2)


    def make_gif(
            self,
            img_lists: torch.Tensor,
            gif_shape,
            duration_ms,
            hold_final_ms,
            file_name,
    ):

        rows, cols = gif_shape
        sample_batch_size = rows * cols

        L = []

        for img in img_lists:
            img = img.detach().cpu().clamp(-1, 1) 
            img = (img + 1) / 2.

            inp = img[: sample_batch_size]

            grid_tensor = make_grid(inp, nrow=cols, padding=2, normalize=False)

            grid_numpy = (grid_tensor.permute(1, 2, 0).numpy() * 255).astype("uint8")

            if grid_numpy.shape[2] == 1:
                grid_numpy = grid_numpy.squeeze(2)

            L.append(Image.fromarray(grid_numpy))

        cut = int(0.7 * len(L))
        frames = L[:cut:100] + L[cut::5]
        if frames[-1] is not L[-1]:
            frames.append(L[-1])

        durations = [duration_ms] * (len(frames) - 1) + [hold_final_ms]
        samples_dir = f'{self.run_folder}/samples'

        frames[0].save(
            f"{samples_dir}/{file_name}",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0
        )

        # print(f"GIF created!")
            

        
    def generate_to_folder(
            self,
            n_samples: int = 50000,
            bs: int = 256,
            out_dir: str | None = None,

    ):
        out_dir = out_dir or f'{self.run_folder}/samples/fid_{self.mode}_{self.weights}'
        os.makedirs(out_dir, exist_ok=True)

        C = self.cfg.model.in_channels
        H, W = tuple(self.cfg.model.in_size)

        for start in tqdm(range(0, n_samples, bs), desc=f"Generating {n_samples}"):
            # 0, 256, 512, .... 49920 
            b = min(bs, n_samples - start)

            if os.path.exists(f'{out_dir}/{start + b - 1:05d}.png'):
                continue
            x = self.sample(shape=(b, C, H, W), return_all_timesteps=False, progress=False)
            self.save_final_images(x, start_idx=start, folder=out_dir)



if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", help="trainer folder", type=str)
    parser.add_argument("--mode", help='checkpoint mode', default='latest', type=str)
    parser.add_argument("--device", help='device where to work on', default='cuda', type=str)

    args = parser.parse_args()

    # run_dir = "/home/joh/Sync/pro/ddpm/experiments/CIFAR10/baseline_bs32_epoch500_20261022-234515"
    run_dir = args.run_dir
    mode = args.mode
    device = args.device

    engine = InferenceEngine(run_folder=run_dir, mode=mode, device=device)
    out = engine.sample(
        shape=(16, 3, 32, 32),
        return_all_timesteps=True
    )
    print(out.shape)
    final_tensors = out[-1]
    engine.save_final_images(final_tensors)
    engine.make_gif(
        img_lists=out,
        gif_shape=(4,4),
        duration_ms=50,
        hold_final_ms=3000,
        file_name="test.gif"
    )

    # engine.generate_to_folder(
    #     n_samples=10000,
    #     bs=64,
    #     out_dir=None
    # )

#     save_image((out[-1].clamp(-1, 1) +1 )/2, fp="t.png", nrow=4)
        

