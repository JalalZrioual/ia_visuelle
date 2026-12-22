"""Évaluation sur le jeu de test : python -m src.evaluate --config ..."""
import argparse
import csv
import sys
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import load_split, to_float
from .inpaint import Inpainter
from .masks import KINDS, RATIOS, make_mask
from .metrics import diversity, l1_hole, make_lpips, psnr_hole, ssim_hole
from .utils import load_config, results_dir, seed_all, to_uint8

NAMES = {"simple": "Diffusion (simple)", "gan": "GAN", "pixelcnn": "VQ-VAE + PixelCNN",
         "plafond_vq": "Plafond VQ-VAE (vrais codes)"}
STYLE = {"simple": ("#6b7280", "s"), "gan": ("#c2570c", "^"),
         "pixelcnn": ("#1d4ed8", "o"), "plafond_vq": ("#93b4f5", "d")}


def batch_masks(n, size, kind, ratio, seed):
    rng = np.random.default_rng(seed)
    return torch.from_numpy(np.stack([make_mask(size, kind, ratio, rng) for _ in range(n)]))[:, None]


def timed(f, *a, **k):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    r = f(*a, **k)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return r, time.perf_counter() - t


def figures_only(cfg):
    """Refait tableaux et figures depuis metrics.csv, sans recalculer les mesures."""
    out = results_dir(cfg)
    with open(out / "metrics.csv", newline="") as f:
        rows = [{k: v if k in ("masque", "methode") else float(v) for k, v in r.items()}
                for r in csv.DictReader(f)]
    report(rows, Inpainter(cfg), to_float(load_split(cfg, "test")[: cfg["eval"]["n_images"]]), out)


def report(rows, inp, test, out):
    summarize(rows, out, len(test))
    plot_size(rows, out)
    figure_examples(inp, test, out)
    figure_proposals(inp, test, out)


def evaluate(cfg):
    seed_all(cfg["seed"])
    e, inp = cfg["eval"], Inpainter(cfg)
    dev, out = inp.device, results_dir(cfg)
    test = to_float(load_split(cfg, "test")[: e["n_images"]])
    lp = make_lpips(dev)
    rows = []
    for ki, kind in enumerate(KINDS):
        for ratio in RATIOS:
            masks = batch_masks(len(test), cfg["image_size"], kind, ratio, 1000 * ki + int(100 * ratio))
            for s in range(0, len(test), e["batch_size"]):
                x = test[s:s + e["batch_size"]].to(dev)
                m = masks[s:s + e["batch_size"]].to(dev)
                res = {"simple": timed(inp.simple, x, m), "gan": timed(inp.gan, x, m),
                       "pixelcnn": timed(inp.pixelcnn, x, m, e["n_samples"], seed=s),
                       "plafond_vq": timed(inp.vq_ceiling, x, m)}
                for name, (y, sec) in res.items():
                    # PixelCNN : moyenne des scores des n propositions (pas la meilleure).
                    ys = y.unbind(1) if name == "pixelcnn" else [y]
                    score = lambda f: torch.stack([f(v) for v in ys]).mean(0).cpu()
                    vals = {"psnr": score(lambda v: psnr_hole(v, x, m)),
                            "ssim": score(lambda v: ssim_hole(v, x, m)),
                            "l1": score(lambda v: l1_hole(v, x, m))}
                    if lp:
                        vals["lpips"] = score(lambda v: lp(v, x))
                    vals["diversite"] = (diversity(y, m).cpu() if name == "pixelcnn"
                                         else torch.zeros(len(x)))
                    for i in range(len(x)):
                        rows.append({"image": s + i, "masque": kind, "taille": ratio, "methode": name,
                                     **{k: round(v[i].item(), 5) for k, v in vals.items()},
                                     "sec_par_image": round(sec / len(x), 5)})
            print("évalué :", kind, ratio, flush=True)
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    report(rows, inp, test, out)


def aggregate(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    cols = [c for c in ("psnr", "ssim", "l1", "lpips", "diversite", "sec_par_image") if c in rows[0]]
    return {k: {c: (np.mean([r[c] for r in v]), np.std([r[c] for r in v])) for c in cols}
            for k, v in g.items()}


def summarize(rows, out, n):
    lines = [f"# Résultats ({out.name})", "",
             f"{n} images de test, trous mesurés uniquement. Moyenne ± écart type entre images.", ""]
    titles = {"psnr": "PSNR (dB) ↑", "ssim": "SSIM ↑", "l1": "L1 ↓", "lpips": "LPIPS ↓",
              "diversite": "Diversité", "sec_par_image": "s / image"}
    for key, label in (("taille", "Taille du trou"), ("masque", "Forme du trou")):
        agg = aggregate(rows, key, "methode")
        cols = list(next(iter(agg.values())))
        lines += [f"## Par {label.lower()}", "",
                  f"| {label} | Méthode | " + " | ".join(titles[c] for c in cols) + " |",
                  "|" + "---|" * (len(cols) + 2)]
        for (k, meth), v in agg.items():
            k = f"{k:.0%}" if key == "taille" else k
            cells = [f"{v[c][0]:.3f}" if c == "sec_par_image" else f"{v[c][0]:.3f} ± {v[c][1]:.3f}"
                     for c in cols]
            lines.append(f"| {k} | {NAMES[meth]} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["Le temps du PixelCNN couvre toutes les propositions. Le plafond VQ-VAE utilise la vraie "
              "image : c'est une borne de diagnostic, pas une méthode utilisable.", ""]
    (out / "resume.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def plot_size(rows, out):
    agg = aggregate(rows, "methode", "taille")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (c, title) in zip(axes, (("psnr", "PSNR dans le trou (dB)"), ("ssim", "SSIM dans le trou"))):
        for meth, (color, mark) in STYLE.items():
            ax.plot([100 * r for r in RATIOS], [agg[meth, r][c][0] for r in RATIOS], color=color,
                    marker=mark, lw=2, ls="--" if meth == "plafond_vq" else "-", label=NAMES[meth])
        ax.set(title=title, xlabel="Surface manquante (%)", xticks=[10, 20, 40])
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "effet_taille.png", dpi=150)
    plt.close(fig)


def damaged(x, m):
    return x * (1 - m) + m  # trou affiché en blanc


def show_grid(rows, titles, path):
    fig, axes = plt.subplots(len(rows), len(titles), squeeze=False,
                             figsize=(1.7 * len(titles), 1.75 * len(rows) + 0.3))
    for r, row in enumerate(rows):
        for c, im in enumerate(row):
            axes[r, c].imshow(to_uint8(im))
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=8)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_examples(inp, test, out):
    """Une ligne par (forme, taille) ; les premières images du test, sans sélection."""
    rows, i = [], 0
    for ki, kind in enumerate(KINDS):
        for ratio in RATIOS:
            x = test[i % len(test)][None].to(inp.device)
            m = batch_masks(1, x.shape[-1], kind, ratio, 77 + i).to(inp.device)
            rows.append([x[0], damaged(x, m)[0], inp.simple(x, m)[0], inp.gan(x, m)[0],
                         inp.pixelcnn(x, m, 1, seed=i)[0, 0]])
            i += 1
    show_grid(rows, ["Originale", "Abîmée", "Diffusion", "GAN", "VQ-VAE + PixelCNN"], out / "exemples.png")


def figure_proposals(inp, test, out):
    x = test[:4].to(inp.device)
    m = batch_masks(len(x), x.shape[-1], "central", 0.2, 5).to(inp.device)
    p = inp.pixelcnn(x, m, 4, seed=1)
    show_grid([[x[i], damaged(x, m)[i], *p[i]] for i in range(len(x))],
              ["Originale", "Abîmée"] + [f"Proposition {k}" for k in range(1, 5)], out / "propositions.png")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # console Windows
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/zellige128.yaml")
    p.add_argument("--figures-only", action="store_true", help="repart de metrics.csv")
    a = p.parse_args()
    (figures_only if a.figures_only else evaluate)(load_config(a.config))
