"""Vérifications des points où une erreur fausserait les résultats."""
import numpy as np
import pytest
import torch

from src.baseline import diffusion_fill
from src.masks import KINDS, RATIOS, make_mask, missing_codes
from src.metrics import psnr_hole, ssim_hole
from src.models import Generator, PixelCNN, VQVAE


@pytest.mark.parametrize("size", [64, 128])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("ratio", RATIOS)
def test_surface_masque(size, kind, ratio):
    rng = np.random.default_rng(0)
    a = np.mean([make_mask(size, kind, ratio, rng).mean() for _ in range(20)])
    assert abs(a - ratio) < 0.02


def test_pixelcnn_causal():
    """La sortie en (r,c) ne dépend que des positions strictement précédentes."""
    net = PixelCNN(16, 16, 3, dropout=0.0).eval()
    e = torch.randn(1, 16, 8, 8, requires_grad=True)
    net.emb.forward = lambda _: e.permute(0, 2, 3, 1)
    net(torch.zeros(1, 8, 8, dtype=torch.long), torch.zeros(1, 16, 8, 8))[0, :, 4, 3].sum().backward()
    used = (e.grad.abs().sum((0, 1)) > 0).flatten()
    pos = 4 * 8 + 3
    assert not used[pos:].any()
    assert used[pos - 1] and used[pos - 8] and used[pos - 5]  # gauche, haut, haut-droite


def test_completion_garde_codes_connus():
    net = PixelCNN(16, 16, 2).eval()
    idx = torch.randint(0, 16, (2, 8, 8))
    miss = torch.zeros(2, 8, 8, dtype=torch.bool)
    miss[0, 2:5, 2:5] = True
    out = net.complete(idx, miss, torch.zeros(2, 16, 8, 8))
    assert torch.equal(out[~miss], idx[~miss])


def test_aucune_fuite_du_trou():
    """Changer le contenu caché ne doit rien changer aux entrées des modèles."""
    x = torch.rand(1, 3, 64, 64) * 2 - 1
    m = torch.zeros(1, 1, 64, 64)
    m[..., 20:40, 20:40] = 1
    y = torch.where(m > 0, torch.rand_like(x), x)
    G, P = Generator(16).eval(), PixelCNN(16, 16, 2).eval()
    assert torch.equal(G(x, m), G(y, m))
    assert torch.equal(P.condition(x, m), P.condition(y, m))
    assert torch.equal(diffusion_fill(x, m), diffusion_fill(y, m))


def test_diffusion_exacte_sur_degrade():
    t = torch.linspace(-1, 1, 32)
    x = t.expand(1, 3, 32, 32).clone()
    m = torch.zeros(1, 1, 32, 32)
    m[..., 8:20, 8:20] = 1
    assert torch.allclose(diffusion_fill(x, m), x, atol=1e-5)


def test_codes_manquants_et_vqvae():
    m = torch.zeros(1, 1, 64, 64)
    m[..., 20:24, 20:24] = 1
    assert missing_codes(m, 4, 0).sum() == 1 and missing_codes(m, 4, 1).sum() == 9
    rec, idx, _ = VQVAE(16, 8, 32, 4)(torch.rand(2, 3, 64, 64))
    assert rec.shape == (2, 3, 64, 64) and idx.shape == (2, 16, 16)


def test_metriques():
    x, m = torch.rand(2, 3, 64, 64) * 2 - 1, torch.ones(2, 1, 64, 64)
    assert torch.allclose(ssim_hole(x, x, m), torch.ones(2), atol=1e-4)
    # écart constant de 0,1 sur l'échelle [0,1] -> 20 dB
    assert torch.allclose(psnr_hole(x, x + 0.2, m), torch.full((2,), 20.0), atol=1e-3)
