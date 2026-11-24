#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-10-20 17:58:27
Author: joh
"""

from ddpm.models.models import DiffusionModel
import torch.nn as nn
import torch 
from omegaconf import OmegaConf
from einops import rearrange
from torchvision.utils import make_grid, save_image
from PIL import Image
from typing import Union

class InferenceEngine():

    def __init__(
            self,
            run_folder: str,
            mode: str,
            device,

    ):
        self.device = device
        self.run_folder = run_folder
        self.mode = mode

        self.init()

    def init(
            self,
    ):
        checkpoint_file = f'{self.run_folder}/checkpoints/{self.mode}_model.pt'
        checkpoint = torch.load(f=checkpoint_file, weights_only=False)
        model_state_dict = checkpoint['model_state_dict']
        cfg_file = f'{self.run_folder}/config.yaml'
        cfg = OmegaConf.load(cfg_file)
        model_cfg = cfg.model
        model = DiffusionModel(
                    T=model_cfg.diffusion_steps, 
                    in_channels=model_cfg.in_channels, 
                    in_size=tuple(model_cfg.in_size)
        )
        # print(f"Model_state_dict de bug : {model_state_dict.keys()}")
        model.load_state_dict(state_dict=model_state_dict, strict=True)
        self.timesteps = model_cfg.diffusion_steps

        self.cfg = cfg
        self.model = model.to(self.device)

        print(f"Model init!")


    @torch.no_grad()
    def sample(
            self,
            shape,
            return_all_timesteps,
    ):
        print(f"Sampling....")
        self.model.eval()
        bs = shape[0]
        x = torch.randn(shape, device=self.device)

        img_list = [x]

        for t in reversed(range(1, self.timesteps)):
            # print(f"Timesteps: {t}")
            x = self.model.sampling(x, t)
            img_list.append(x)


        if return_all_timesteps:
            return torch.stack(img_list, dim=0)
        else:
            return x


    def save_final_images(
            self,
            x: torch.Tensor,
    ):
        None

    def make_gif(
            self,
            img_lists: torch.Tensor,
            gif_shape,
            duration_ms,
            n_hold_final,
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

        frames = L[:700:100] + L[700::5]
        if n_hold_final > 0:
            last_img = L[-1]
            for _ in range(n_hold_final):
                frames.append(last_img)

        samples_dir = f'{self.run_folder}/samples'

        frames[0].save(
            f"{samples_dir}/{file_name}",
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0
        )

        # print(f"GIF created!")
            

        
if __name__ == "__main__":

    run_dir = "/home/joh/Sync/pro/ddpm/experiments/CIFAR10/baseline_bs32_epoch500_20261022-234515"
    mode = "latest"
    device = "cuda"

    engine = InferenceEngine(run_folder=run_dir, mode=mode, device=device)
    out = engine.sample(
        shape=(16, 3, 32, 32),
        return_all_timesteps=True
    )
    print(out.shape)
# 
    engine.make_gif(
        img_lists=out,
        gif_shape=(4,4),
        duration_ms=5,
        n_hold_final=1000,
        file_name="test.gif"
    )
#     save_image((out[-1].clamp(-1, 1) +1 )/2, fp="t.png", nrow=4)
        
