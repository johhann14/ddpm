#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-20 10:56:55
Author: joh
"""

import pytest
from ddpm.serving.registry import set_alias, resolve
import os
#tmp path fixture de pytest
def test_rollback(tmp_path):
    for v in (1, 2):
        os.makedirs(tmp_path / "ddpm" / f"v{v}", exist_ok=True)

    set_alias(name="ddpm", alias="best", version=1, root=tmp_path)

    path = resolve("ddpm@best", root=tmp_path)
    assert str(path) == f"{tmp_path}/ddpm/v1"

    set_alias(name="ddpm", alias="best", version=2, root=tmp_path)

    path = resolve("ddpm@best", root=tmp_path)
    assert str(path) == f"{tmp_path}/ddpm/v2"

    set_alias(name="ddpm", alias="best", version=1, root=tmp_path)

    path = resolve("ddpm@best", root=tmp_path)
    assert str(path) == f"{tmp_path}/ddpm/v1"


def test_set_alias_invalid_version(tmp_path):
    os.makedirs(tmp_path / "ddpm" / f"v{1}", exist_ok=True)
    with pytest.raises(ValueError):
        set_alias(name="ddpm", alias="best", version=2, root=tmp_path)
