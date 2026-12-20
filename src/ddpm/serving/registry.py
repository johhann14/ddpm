#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Creation date: 2026-12-18 20:11:57
Author: joh
"""


from pathlib import Path
import os
import json
REGISTRY_ROOT = Path(__file__).parents[3] /  "registry"



def load_aliases(name: str, root: Path = REGISTRY_ROOT) -> dict[str, int]:
    path = Path(f"{root}/{name}/aliases.json")

    if path.exists():
        return json.loads(path.read_text())
    
    with open(path, "w") as f:
        json.dump({}, fp=f, indent=2)
    return {}


def set_alias(name: str, 
              alias: str, 
              version: int, 
              root: Path = REGISTRY_ROOT
) -> None:

    path = Path(root) / name / f"v{version}"
    if path.exists() is False:
        raise ValueError(f"version doesnt exist")
    aliases = load_aliases(name, root)
    aliases[alias] = version

    aliases_json_path = Path(f"{root}/{name}/aliases.json")
    aliases_json_tmp_path = Path(f"{root}/{name}/aliases_tmp.json")

    aliases_json_tmp_path.write_text(json.dumps(aliases, indent=2))

    os.replace(aliases_json_tmp_path, aliases_json_path)




def resolve(uri: str, root: Path = REGISTRY_ROOT) -> Path:
    """
    given a uri, should return the path of the artifact
    """
    root = Path(root)
    # ddpm-cifar@test
    if "@" in uri:
        name, alias = uri.split(sep="@", maxsplit=1)
        aliases = load_aliases(name=name, root=root)
        if alias not in aliases:
            raise KeyError(f"unknown alias")

        path = root / name / f"v{aliases[alias]}"

        if path.exists():
            return path
        raise FileNotFoundError(f"{name} v{aliases[alias]} doesnt exist. Path : {path}")


    if "/" in uri:
        name, version = uri.split("/", 1)

        path = root / name / f"v{version}"

        if path.exists():
            return path
        raise FileNotFoundError(f"{name} v{version} doesnt exist")


    raise ValueError(f"uri not valid: should be either 'name@alias' or 'name/version'")




if __name__ == "__main__":

    set_alias(name="ddpm-cifar10", alias="test", version=1)
    print(resolve(uri="CIFAR10_ddpm@test"))
    print(resolve(uri="CIFAR10_ddpm/1"))