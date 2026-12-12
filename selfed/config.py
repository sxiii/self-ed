"""Config loading. YAML -> nested dict with sane defaults."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

DEFAULTS_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


def load_config(path: str | None = None) -> dict:
    with open(DEFAULTS_PATH) as f:
        cfg = yaml.safe_load(f)
    if path:
        with open(path) as f:
            override = yaml.safe_load(f) or {}
        cfg = _deep_merge(cfg, override)
    cfg = _abs_paths(cfg)
    return cfg


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _abs_paths(cfg: dict) -> dict:
    for key in ("db", "workdir", "models"):
        p = Path(cfg["paths"].get(key, key))
        cfg["paths"][key] = str(p if p.is_absolute() else Path.cwd() / p)
    return cfg


def env(name: str) -> str:
    return os.environ.get(name, "")