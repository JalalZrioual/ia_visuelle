"""Méthode simple : inpainting par diffusion (équation de Laplace).

Chaque pixel manquant devient la moyenne de ses 4 voisins ; les couleurs du
bord se propagent donc vers l'intérieur. Aucun apprentissage.
"""
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def diffusion_fill_np(img, mask):
    """img (H,W,C) float, mask (H,W) avec 1 = manquant."""
    out = img.copy()
    ys, xs = np.nonzero(mask > 0.5)
    n = len(ys)
    if n == 0:
        return out
    if n == mask.size:
        raise ValueError("L'image est entièrement masquée.")
    h, w = mask.shape
    idx = -np.ones((h, w), int)
    idx[ys, xs] = np.arange(n)
    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    b = np.zeros((n, img.shape[2]))
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        yy, xx = ys + dy, xs + dx
        ok = np.nonzero((yy >= 0) & (yy < h) & (xx >= 0) & (xx < w))[0]
        diag[ok] += 1
        j = idx[yy[ok], xx[ok]]
        inside = j >= 0
        rows.append(ok[inside]); cols.append(j[inside]); vals.append(-np.ones(inside.sum()))
        k = ok[~inside]
        b[k] += img[yy[k], xx[k]]
    rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(diag)
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(n, n)).tocsc()
    out[ys, xs] = splu(A).solve(b)
    return out


def diffusion_fill(x, mask):
    """Version par lot : x (B,C,H,W) dans [-1,1], mask (B,1,H,W)."""
    # Le contenu du trou est effacé AVANT le calcul : aucune fuite possible.
    x = x * (1 - mask)
    a = x.detach().cpu().double().permute(0, 2, 3, 1).numpy()
    m = mask.detach().cpu().numpy()[:, 0]
    out = np.stack([diffusion_fill_np(i, j) for i, j in zip(a, m)])
    return torch.from_numpy(out).permute(0, 3, 1, 2).to(x)
