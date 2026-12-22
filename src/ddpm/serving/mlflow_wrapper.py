#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-21 11:01:58
Author: joh
"""

import mlflow

from ddpm.serving.predictor import DDPMPredictor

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

    # pyfunc.PythonModel expects df type for model_input
    def predict(self, context, model_input, params = None):
        seed = (params or {}).get("seed")
        # bc seed iin mlflow is an int and for random geenration seed needs to be None
        if seed is not None and seed < 0:
            seed = None

        return self.predictor.predict(
            inputs={"n_samples": int(model_input["n_samples"].iloc[0])},
            params={"seed": seed},
        )

    