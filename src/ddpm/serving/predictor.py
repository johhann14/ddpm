#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-18 17:20:54
Author: joh
"""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
import json 
import torch
import numpy as np

from ddpm.inference.inference import InferenceEngine

def load_json(json_path: Path | str):
    json_path = Path(json_path)
    return json.loads(json_path.read_text())


class Predictor(ABC):
    @abstractmethod
    def load (self, artifact_path: Path, device:str) -> None: ...

    @abstractmethod
    def predict(self, inputs: Any, params: dict) -> Any: ...



class DDPMPredictor(Predictor):
    def load(self, artifact_path, device):
        self.engine = InferenceEngine.from_artifact(artifact_path=artifact_path, device=device)
        self.meta = load_json(f"{artifact_path}/meta.json")


    #     def sample(
    #         self,
    #         shape,
    #         return_all_timesteps,
    #         progress: bool = True
    # ):


#    def sample(
#             self,
#             shape,
#             return_all_timesteps,
#             progress: bool = True
#     ):
# shape: (n, 3, 32, 32)
    def predict(self, inputs: dict, params: dict) -> np.ndarray:
        n_samples = inputs.get("n_samples", None)
        seed = params.get("seed", None)
        H, W = tuple(self.meta["model"]["in_size"])
        if n_samples is None:
            raise ValueError(f"no n_samples in inputs")

        # tensor b,c,h,w
        images = self.engine.sample(
            shape=(n_samples, 3, H, W),
            return_all_timesteps=False,
            progress=False,
            seed=seed,
        )
        images = self.engine.to_img(images) * 255
        images = images.round().to(torch.uint8)
        images = images.permute(0, 2, 3, 1).cpu().numpy() 
        return images



if __name__ == "__main__":
    predictor = DDPMPredictor()
    predictor.load(artifact_path="/home/joh/Sync/pro/ddpm/registry/ddpm-cifar10/v1", device="cpu")

