"""Motifs géométriques PROCÉDURAUX, pour tester le pipeline sans télécharger.

Ce ne sont pas de vrais zelliges : ne pas présenter leurs résultats comme
ceux du projet.   python data/make_synthetic.py --n 1000
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PALETTE = [(18, 74, 134), (0, 122, 110), (196, 142, 32), (150, 46, 36),
           (24, 32, 48), (64, 140, 180), (92, 60, 36), (38, 110, 62)]


def star(cx, cy, r, inner, n, rot):
    a = rot + np.pi * np.arange(2 * n) / n
    rad = np.where(np.arange(2 * n) % 2 == 0, r, r * inner)
    return [(cx + p * np.cos(t), cy + p * np.sin(t)) for p, t in zip(rad, a)]


def pattern(rng, size=128):
    s = size * 3
    ivory = tuple(int(v) for v in np.array([236, 226, 204]) + rng.integers(-12, 12, 3))
    colors = [PALETTE[i] for i in rng.permutation(len(PALETTE))[:3]]
    img = Image.new("RGB", (s, s), ivory)
    d = ImageDraw.Draw(img)
    cell = s / rng.uniform(1.8, 3.6)
    n, inner = int(rng.choice([4, 6, 8])), rng.uniform(0.5, 0.78)
    rot = rng.choice([0, np.pi / n])
    ox, oy = rng.uniform(0, cell, 2)
    big, small = rng.uniform(0.42, 0.55), rng.uniform(0.18, 0.32)
    for i in range(-2, 6):
        for j in range(-2, 6):
            cx, cy = ox + i * cell, oy + j * cell
            alt = colors[(i + j) % 2]
            d.polygon(star(cx, cy, big * cell, inner, n, rot), fill=alt, outline=ivory, width=4)
            d.polygon(star(cx, cy, big * cell * 0.5, inner, n, rot), fill=ivory)
            d.polygon(star(cx, cy, big * cell * 0.3, inner, n, rot), fill=colors[2])
            d.polygon(star(cx + cell / 2, cy + cell / 2, small * cell, 0.6, 4, 0), fill=colors[2])
    img = img.rotate(rng.choice([0, 45]) + rng.normal(0, 2), Image.BICUBIC)
    c = s // 6
    a = np.asarray(img.crop((c, c, s - c, s - c)).resize((size, size), Image.LANCZOS), float)
    yy, xx = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    light = 1 + rng.uniform(-0.15, 0.15) * xx + rng.uniform(-0.15, 0.15) * yy
    a = a * light[..., None] + rng.normal(0, 4, a.shape)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1000)
    n = p.parse_args().n
    out = Path(__file__).resolve().parent / "synthetic"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    for k in range(n):
        pattern(rng).save(out / f"motif_{k:04d}.png")
    print(f"{n} motifs dans {out}")
