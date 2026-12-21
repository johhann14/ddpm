#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-21 11:01:58
Author: joh
"""

from typing import List, Union
import mlflow

from ddpm.serving.predictor import DDPMPredictor

"""
PythonModelContext 
===


    def __init__(self, artifacts, model_config):
        Args:
            artifacts: A dictionary of ``<name, artifact_path>`` entries, where ``artifact_path``
                is an absolute filesystem path to a given artifact.
            model_config: The model configuration to make available to the model at
                loading time.
        self._artifacts = artifacts
        self._model_config = model_config

        

model_config va dependre de l'arg quand on va load
"""



class DDPMPyFunc(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        config = context.model_config
        self.predictor = DDPMPredictor()
        self.predictor.load(
            artifact_path=context.artifacts["model_dir"],
            device=config["device"]
        )

    #model input is a df
    def predict(self, context, model_input, params = None):
        seed = (params or {}).get("seed")
        # bc seed iin mlflow is an int and for random geenration seed needs to be None
        if seed is not None and seed < 0:
            seed = None

        return self.predictor.predict(
            inputs={"n_samples": int(model_input["n_samples"].iloc[0])},
            params={"seed": seed},
        )

    