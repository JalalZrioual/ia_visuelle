"""Configuration, graine aléatoire, chemins et checkpoints."""
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path):
    path = Path(path)
    if not path.exists():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ckpt_dir(cfg):
    d = ROOT / "checkpoints" / cfg["name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def results_dir(cfg):
    d = ROOT / "results" / cfg["name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def to_uint8(x):
    """Tenseur (C,H,W) dans [-1,1] -> tableau (H,W,C) uint8."""
    x = ((x.detach().cpu().clamp(-1, 1) + 1) * 127.5).round()
    return x.byte().permute(1, 2, 0).numpy()
