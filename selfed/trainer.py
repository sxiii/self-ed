"""Trainer: builds the LLaMA-Factory dataset config and launches QLoRA training.

This module deliberately shells out to `llamafactory-cli train` — the training
stack (ROCm torch, bitsandbytes, PEFT) stays pinned and maintained outside
this repo. self-ed owns data, gating, and versioning; not the trainer internals.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path

import yaml

from .curator import build_dataset
from .store import Store

log = logging.getLogger(__name__)


def prepare_dataset(store: Store, cfg: dict) -> tuple[str, str, int]:
    """Curate + build dataset; write LLaMA-Factory dataset_info. Returns
    (dataset_version, jsonl_path, n_examples)."""
    from .curator import curate
    curate(store, cfg)
    version, path, n = build_dataset(store, cfg)
    # LLaMA-Factory expects dataset_info.json pointing at our file
    data_dir = Path(cfg["paths"]["workdir"]) / "lf-data"
    data_dir.mkdir(parents=True, exist_ok=True)
    info = {"selfed_pool": {"file_name": Path(path).name}}
    (data_dir / "dataset_info.json").write_text(json.dumps(info, indent=2))
    return version, path, n


def train(store: Store, cfg: dict, dataset_version: str | None = None) -> dict:
    """Run one QLoRA training job. Returns train metadata dict.

    Raises RuntimeError on failure (loop counts consecutive failures).
    """
    tcfg = cfg["training"]
    if dataset_version is None:
        dataset_version, ds_path, n = prepare_dataset(store, cfg)
    else:
        row = store.db.execute("SELECT * FROM datasets WHERE version=?",
                               (dataset_version,)).fetchone()
        ds_path, n = row["path"], row["n_examples"]
        if not n:
            raise RuntimeError(f"dataset {dataset_version} is empty")

    parent = store.current_version()
    parent_v = parent["version"] if parent else None
    new_version = store.next_version_id("m_")
    out_dir = str(Path(cfg["paths"]["workdir"]) / f"adapters_{new_version}")

    # materialize LLaMA-Factory config
    with open(tcfg["config"]) as f:
        lf_cfg = yaml.safe_load(f)
    lf_cfg["output_dir"] = out_dir
    lf_cfg["dataset_dir"] = str(Path(cfg["paths"]["workdir"]) / "lf-data")
    if parent and parent["kind"] == "merged":
        lf_cfg["model_name_or_path"] = parent["path"]
    cfg_path = str(Path(cfg["paths"]["workdir"]) / f"lf_{new_version}.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(lf_cfg, f)

    env = {**os.environ, "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True"}
    cmd = ["llamafactory-cli", "train", cfg_path]
    log.info("launching: %s", " ".join(cmd))
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"llamafactory-cli exited {r.returncode}")

    meta = {
        "dataset_version": dataset_version,
        "n_examples": n,
        "parent": parent_v,
        "config": cfg_path,
        "output_dir": out_dir,
    }
    store.add_model_version(new_version, "lora", out_dir, parent_v,
                            dataset_version, meta)
    log.info("trained %s from dataset %s (%d examples)", new_version,
             dataset_version, n)
    return meta