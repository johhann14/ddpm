#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-21 11:01:58
Author: joh
"""

import mlflow
from ddpm.serving.predictor import DDPMPredictor
from pydantic import BaseModel
from typing import Any
import numpy as np

# model input dans predict input : input and params
class DDPMInput(BaseModel):
    n_samples: int 
    seed: int | None = None



class DDPMPyFunc(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        # context is built when pyfunc.load_model() is called
        # context is an mlflow object that has properties: artifacts, model_config
        config = context.model_config
        self.predictor = DDPMPredictor()
        self.predictor.load(
            artifact_path=context.artifacts["model_dir"],
            device=config["device"]
        )

    # pyfunc.PythonModel expect batch of record
    def predict(self, context, model_input: list[DDPMInput], params = None) -> list[np.ndarray]:
        # suppose only one record
        if len(model_input) != 1:
            raise ValueError(f"Expect exactly 1 record, got {len(model_input)} records")

        rec = model_input[0]
        seed = rec.seed
        
        # seed = (params or {}).get("seed")
        # bc seed iin mlflow is an int and for random geenration seed needs to be None
        if seed is not None and seed < 0:
            seed = None

        return self.predictor.predict(
            inputs={"n_samples": rec.n_samples},
            params={"seed": seed},
        )

    