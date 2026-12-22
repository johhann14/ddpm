#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-21 15:58:49
Author: joh
"""

import argparse
from pathlib import Path

import mlflow
from mlflow import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
NAME = "ddpm-cifar10"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="To set alias for a given version for a given model within mlflow")
    parser.add_argument('--name', type=str, default=NAME, help="Name of the existing model in mlflow")
    parser.add_argument('--v', type=int, required=True, help="Version of the model")
    parser.add_argument('--a', type=str, required=True, help='Alias to put')

    args = parser.parse_args()

    mlflow.set_tracking_uri(uri=f"sqlite:///{PROJECT_ROOT}/mlflow.db")
    client = MlflowClient()

    client.set_registered_model_alias(name=args.name, alias=args.a, version=args.v)
    print(f"Model:{args.name} alias: {args.a} set to v{args.v}")