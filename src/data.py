"""Chargement, dédoublonnage et découpage reproductible des images."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.sparse.csgraph import connected_components

from .utils import ROOT, results_dir

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_rgb(path_or_img, size):
    img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    img = ImageOps.exif_transpose(img).convert("RGB")
    return ImageOps.fit(img, (size, size), Image.LANCZOS)  # recadrage central


def find_groups(images, threshold=0.93):
    """Regroupe les quasi-doublons, y compris pivotés de 90° ou retournés.

    Deux images sont liées si leurs vignettes 16 x 16 en couleur ont une
    corrélation supérieure au seuil. Renvoie un numéro de groupe par image.
    """
    t = np.stack([np.asarray(im.resize((16, 16), Image.BOX), np.float32) for im in images])

    def unit(a):
        a = a.reshape(len(a), -1)
        a = a - a.mean(1, keepdims=True)
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)

    ref, link = unit(t), np.zeros((len(t), len(t)), bool)
    for flip in (False, True):
        for k in range(4):
            v = np.rot90(t[:, :, ::-1] if flip else t, k, (1, 2))
            link |= ref @ unit(v).T > threshold
    return connected_components(link, directed=False)[1]


def make_splits(cfg):
    """70/15/15 par GROUPE de quasi-doublons, pour éviter toute fuite."""
    base = ROOT / cfg["data_dir"]
    files = sorted(p for p in base.rglob("*") if p.suffix.lower() in EXT)
    if cfg.get("only_folder"):
        files = [p for p in files if p.parent.name == cfg["only_folder"]]
    if not files:
        raise SystemExit(f"Aucune image dans {base}. Voir data/README.md.")
    rng = np.random.default_rng(cfg["seed"])
    files = [files[i] for i in rng.permutation(len(files))[: cfg["max_images"]]]
    ids = find_groups([load_rgb(p, 64) for p in files])
    groups = {}
    for p, g in zip(files, ids):
        groups.setdefault(g, []).append(p.relative_to(base).as_posix())
    n = len(files)
    n_train, n_val = int(cfg["split"][0] * n), int(cfg["split"][1] * n)
    splits = {"train": [], "val": [], "test": []}
    # Les gros groupes d'abord : ils vont à l'entraînement, le test reste varié.
    for g in sorted(groups.values(), key=len, reverse=True)[: len(groups) // 20]:
        splits["train"] += g
    rest = sorted(groups.values(), key=len, reverse=True)[len(groups) // 20:]
    for i in rng.permutation(len(rest)):
        if len(splits["train"]) < n_train:
            splits["train"] += rest[i]
        elif len(splits["val"]) < n_val:
            splits["val"] += rest[i]
        else:
            splits["test"] += rest[i]
    print(f"{n} images, {len(groups)} groupes distincts ->", {k: len(v) for k, v in splits.items()})
    return splits


def load_split(cfg, split):
    """Tenseur uint8 (N,3,H,W). Le découpage est figé dans splits.json."""
    f = results_dir(cfg) / "splits.json"
    if not f.exists():
        f.write_text(json.dumps(make_splits(cfg), indent=1), encoding="utf-8")
    names = json.loads(f.read_text(encoding="utf-8"))[split]
    base = ROOT / cfg["data_dir"]
    arr = np.stack([np.asarray(load_rgb(base / n, cfg["image_size"])) for n in names])
    return torch.from_numpy(arr).permute(0, 3, 1, 2)


def to_float(x):
    return x.float() / 127.5 - 1


def random_batch(data, n, rng):
    """Lot augmenté : symétries et rotations de 90°, naturelles pour un zellige."""
    x = to_float(data[torch.from_numpy(rng.integers(0, len(data), n))])
    out = []
    for im in x:
        im = torch.rot90(im, int(rng.integers(4)), (1, 2))
        out.append(im.flip(2) if rng.random() < 0.5 else im)
    return torch.stack(out)
