"""GAN d'inpainting, VQ-VAE et PixelCNN conditionnel."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm as sn


def norm(c):
    return nn.GroupNorm(8, c)


# ------------------------------------------------------------------ GAN
class GatedConv(nn.Module):
    """Convolution à porte : apprend à ignorer les pixels manquants."""

    def __init__(self, ci, co, stride=1, dilation=1):
        super().__init__()
        self.conv = nn.Conv2d(ci, 2 * co, 3, stride, dilation, dilation)
        self.norm = norm(co)

    def forward(self, x):
        f, g = self.conv(x).chunk(2, 1)
        return F.silu(self.norm(f)) * torch.sigmoid(g)


class Generator(nn.Module):
    """U-Net à convolutions à porte ; le goulot dilaté voit toute l'image."""

    def __init__(self, base=48):
        super().__init__()
        b = base
        self.e1 = GatedConv(4, b)
        self.e2 = nn.Sequential(GatedConv(b, 2 * b, 2), GatedConv(2 * b, 2 * b))
        self.e3 = nn.Sequential(GatedConv(2 * b, 4 * b, 2), GatedConv(4 * b, 4 * b))
        self.mid = nn.ModuleList([GatedConv(4 * b, 4 * b, dilation=d) for d in (2, 4, 8, 1)])
        self.d2 = GatedConv(6 * b, 2 * b)
        self.d1 = GatedConv(3 * b, b)
        self.out = nn.Conv2d(b, 3, 3, padding=1)

    def forward(self, x, mask):
        a = self.e1(torch.cat([x * (1 - mask), mask], 1))
        b = self.e2(a)
        c = self.e3(b)
        for layer in self.mid:
            c = c + layer(c)
        c = self.d2(torch.cat([F.interpolate(c, scale_factor=2), b], 1))
        c = self.d1(torch.cat([F.interpolate(c, scale_factor=2), a], 1))
        return torch.tanh(self.out(c))


class Discriminator(nn.Module):
    """PatchGAN avec normalisation spectrale, conditionné par le masque."""

    def __init__(self, base=48):
        super().__init__()
        layers, ci = [], 4
        for co in (base, 2 * base, 4 * base):
            layers += [sn(nn.Conv2d(ci, co, 4, 2, 1)), nn.LeakyReLU(0.2)]
            ci = co
        self.net = nn.Sequential(*layers, sn(nn.Conv2d(ci, 1, 3, padding=1)))

    def forward(self, x, mask):
        return self.net(torch.cat([x, mask], 1))


# --------------------------------------------------------------- VQ-VAE
class ResBlock(nn.Module):
    def __init__(self, c, dilation=1, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            norm(c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation),
            norm(c), nn.SiLU(), nn.Dropout2d(dropout), nn.Conv2d(c, c, 1))

    def forward(self, x):
        return x + self.net(x)


def downsampler(ci, c, down):
    layers = []
    while down > 1:
        layers += [nn.Conv2d(ci, c, 4, 2, 1), nn.SiLU()]
        ci, down = c, down // 2
    return layers


class Quantizer(nn.Module):
    """Dictionnaire mis à jour par moyenne mobile (EMA)."""

    def __init__(self, k, dim, decay=0.99):
        super().__init__()
        self.k, self.decay = k, decay
        self.register_buffer("codes", torch.randn(k, dim))
        self.register_buffer("count", torch.ones(k))
        self.register_buffer("total", self.codes.clone())
        self.register_buffer("ready", torch.tensor(False))

    def indices(self, z):
        flat = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])
        return torch.cdist(flat, self.codes).argmin(1).view(z.shape[0], *z.shape[2:])

    def lookup(self, idx):
        return F.embedding(idx, self.codes).permute(0, 3, 1, 2)

    @torch.no_grad()
    def _update(self, z, idx):
        flat = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])
        one = F.one_hot(idx.flatten(), self.k).type_as(flat)
        self.count.lerp_(one.sum(0), 1 - self.decay)
        self.total.lerp_(one.t() @ flat, 1 - self.decay)
        # Les codes inutilisés repartent d'un vecteur réel tiré au hasard.
        dead = self.count < 0.1
        if dead.any():
            pick = flat[torch.randint(len(flat), (int(dead.sum()),), device=z.device)]
            self.total[dead], self.count[dead] = pick, 1.0
        self.codes.copy_(self.total / self.count[:, None])

    def forward(self, z):
        if self.training and not self.ready:
            flat = z.detach().permute(0, 2, 3, 1).reshape(-1, z.shape[1])
            self.codes.copy_(flat[torch.randint(len(flat), (self.k,), device=z.device)])
            self.total.copy_(self.codes)
            self.ready.fill_(True)
        idx = self.indices(z.detach())
        q = self.lookup(idx)
        commit = F.mse_loss(z, q)
        if self.training:
            self._update(z.detach(), idx)
        return z + (q - z).detach(), idx, commit  # gradient "straight-through"


class VQVAE(nn.Module):
    def __init__(self, base=96, dim=64, n_codes=256, down=4):
        super().__init__()
        self.down = down
        self.enc = nn.Sequential(*downsampler(3, base, down), ResBlock(base),
                                 ResBlock(base), nn.Conv2d(base, dim, 1))
        self.vq = Quantizer(n_codes, dim)
        ups, d = [], down
        while d > 1:
            ups += [nn.Upsample(scale_factor=2), nn.Conv2d(base, base, 3, padding=1), nn.SiLU()]
            d //= 2
        self.dec = nn.Sequential(nn.Conv2d(dim, base, 3, padding=1), ResBlock(base),
                                 ResBlock(base), *ups, nn.Conv2d(base, 3, 3, padding=1))

    def encode(self, x):
        return self.vq.indices(self.enc(x))

    def decode(self, idx):
        return self.dec(self.vq.lookup(idx)).clamp(-1, 1)

    def forward(self, x):
        q, idx, commit = self.vq(self.enc(x))
        return self.dec(q), idx, commit


# ------------------------------------------------------------- PixelCNN
def shift_down(x):
    return F.pad(x, (0, 0, 1, 0))[:, :, :-1]


def shift_right(x):
    return F.pad(x, (1, 0))[:, :, :, :-1]


def gate(x):
    a, b = x.chunk(2, 1)
    return torch.tanh(a) * torch.sigmoid(b)


class GatedLayer(nn.Module):
    """Piles verticale et horizontale : pas de « tache aveugle »."""

    def __init__(self, c, k=5, dropout=0.1):
        super().__init__()
        self.k = k
        self.v = nn.Conv2d(c, 2 * c, k)
        self.h = nn.Conv2d(c, 2 * c, (1, k))
        self.v2h = nn.Conv2d(2 * c, 2 * c, 1)
        self.cv = nn.Conv2d(c, 2 * c, 1)
        self.ch = nn.Conv2d(c, 2 * c, 1)
        self.res = nn.Conv2d(c, c, 1)
        self.skip = nn.Conv2d(c, c, 1)
        self.drop = nn.Dropout2d(dropout)

    def forward(self, v, h, cond):
        p = self.k // 2
        fv = self.v(F.pad(v, (p, p, self.k - 1, 0)))         # lignes <= r
        fh = self.h(F.pad(h, (self.k - 1, 0)))               # colonnes strictement à gauche
        fh = fh + self.v2h(shift_down(fv)) + self.ch(cond)   # lignes < r
        out = self.drop(gate(fh))
        return v + gate(fv + self.cv(cond)), h + self.res(out), self.skip(out)


class PixelCNN(nn.Module):
    """p(code | codes précédents, image abîmée, masque).

    Un PixelCNN classique ne voit que le haut et la gauche. Le réseau `cond`
    lui apporte aussi le contexte connu situé en bas et à droite du trou.
    """

    def __init__(self, n_codes=256, channels=96, layers=10, down=4, dropout=0.1):
        super().__init__()
        c = channels
        self.emb = nn.Embedding(n_codes, c)
        self.cond = nn.Sequential(*downsampler(4, c, down),
                                  *[ResBlock(c, d, dropout) for d in (1, 2, 4, 8, 1)])
        self.layers = nn.ModuleList([GatedLayer(c, dropout=dropout) for _ in range(layers)])
        self.out = nn.Sequential(nn.SiLU(), nn.Conv2d(c, c, 1), nn.SiLU(), nn.Conv2d(c, n_codes, 1))

    def condition(self, x, mask):
        return self.cond(torch.cat([x * (1 - mask), mask], 1))

    def forward(self, idx, cond):
        e = self.emb(idx).permute(0, 3, 1, 2)
        v, h, s = e, shift_right(e), 0
        for layer in self.layers:
            v, h, sk = layer(v, h, cond)
            s = s + sk
        return self.out(s)

    @torch.no_grad()
    def complete(self, idx, missing, cond, temperature=1.0, generator=None):
        """Échantillonne, ligne par ligne, uniquement les codes manquants."""
        idx = torch.where(missing, 0, idx)
        for r, c in missing.any(0).nonzero().tolist():
            # Les lignes suivantes n'influencent pas la position (r, c).
            logits = self(idx[:, : r + 1], cond[:, :, : r + 1])[:, :, r, c]
            p = torch.softmax(logits.float() / max(temperature, 1e-4), 1)
            new = torch.multinomial(p, 1, generator=generator)[:, 0]
            idx[:, r, c] = torch.where(missing[:, r, c], new, idx[:, r, c])
        return idx
