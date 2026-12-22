"""Masques de zones manquantes. Convention : 1 = manquant, 0 = connu."""
import numpy as np
import torch
from PIL import Image, ImageDraw

KINDS = ("carre", "irregulier", "central")
RATIOS = (0.10, 0.20, 0.40)


def make_mask(size, kind, ratio, rng):
    """Masque (size,size) float32 couvrant environ `ratio` de l'image."""
    side = int(round(size * ratio ** 0.5))
    m = np.zeros((size, size), np.float32)
    if kind == "central":
        a = (size - side) // 2
        m[a:a + side, a:a + side] = 1
    elif kind == "carre":
        y, x = rng.integers(0, size - side + 1, 2)
        m[y:y + side, x:x + side] = 1
    elif kind == "irregulier":
        # marche aléatoire au pinceau jusqu'à atteindre la surface voulue
        img = Image.new("L", (size, size))
        draw = ImageDraw.Draw(img)
        target = ratio * size * size
        while np.count_nonzero(img) < target:
            p = rng.uniform(0, size, 2)
            angle = rng.uniform(0, 2 * np.pi)
            for _ in range(int(rng.integers(3, 9))):
                angle += rng.normal(0, 0.8)
                q = np.clip(p + rng.uniform(0.04, 0.12) * size *
                            np.array([np.cos(angle), np.sin(angle)]), 0, size - 1)
                w = rng.uniform(0.04, 0.09) * size
                draw.line([*p, *q], fill=1, width=max(2, int(w)))
                draw.ellipse([*(q - w / 2), *(q + w / 2)], fill=1)
                p = q
                if np.count_nonzero(img) >= target:
                    break
        m = np.asarray(img, np.float32).copy()
    else:
        raise ValueError(f"masque inconnu : {kind}")
    return m


def random_masks(n, size, rng):
    """Lot (n,1,H,W) de masques variés pour l'entraînement (8 % à 45 %)."""
    out = [make_mask(size, KINDS[rng.integers(3)], rng.uniform(0.08, 0.45), rng)
           for _ in range(n)]
    return torch.from_numpy(np.stack(out))[:, None]


def missing_codes(mask, down, dilate=1):
    """Codes à prédire : toute cellule touchée par le trou, plus une marge.

    La marge écarte les codes voisins, que le champ réceptif de l'encodeur
    contamine avec le contenu du trou.
    """
    m = torch.nn.functional.max_pool2d(mask, down)
    if dilate:
        m = torch.nn.functional.max_pool2d(m, 2 * dilate + 1, 1, dilate)
    return m[:, 0] > 0
