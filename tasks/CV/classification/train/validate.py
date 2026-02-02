import yaml
from schema import Config
import os
import torch

# Static Validation Process
def static_validate(cfg_dict: dict) -> Config:
    return Config(**cfg_dict)

# Dynamic(Runtime) Validation Process
def runtime_validate(cfg: Config):
    # Dataset Path
    if not os.path.isdir(cfg.dataset.train_dir):
        raise FileNotFoundError(f"Train dir not found: {cfg.dataset.train_dir}")
    
    if not os.path.isdir(cfg.dataset.val_dir):
        raise FileNotFoundError(f"Val dir not founc: {cfg.dataset.val_dir}")

    # num_class Check
    train_dir = cfg.dataset.train_dir

    class_dirs = [
        d for d in os.listdir(train_dir)
        if os.path.isdir(os.path.join(train_dir, d))
    ]

    actual_num_classes = len(class_dirs)

    if actual_num_classes != cfg.dataset.num_classes:
        raise ValueError(
            f"num_classes mismatch: "
            f"config={cfg.dataset.num_classes}, "
            f"actual={actual_num_classes}"
        )