"""PSNR, SSIM, L1 mesurés DANS LE TROU, et diversité des propositions."""
import torch
import torch.nn.functional as F


def _in_hole(v, mask):
    v = v.mean(1, keepdim=True)
    return (v * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3)).clamp(min=1)


def l1_hole(a, b, mask):
    return _in_hole((a - b).abs() / 2, mask)


def psnr_hole(a, b, mask):
    return -10 * torch.log10(_in_hole(((a - b) / 2) ** 2, mask).clamp(min=1e-8))


def ssim_hole(a, b, mask, win=11, sigma=1.5):
    a, b = (a + 1) / 2, (b + 1) / 2
    t = torch.arange(win, device=a.device, dtype=a.dtype) - win // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    k = (g[:, None] * g[None]).expand(a.shape[1], 1, win, win)
    blur = lambda z: F.conv2d(F.pad(z, [win // 2] * 4, mode="reflect"), k, groups=z.shape[1])
    ma, mb = blur(a), blur(b)
    va, vb, cab = blur(a * a) - ma ** 2, blur(b * b) - mb ** 2, blur(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    return _in_hole(s, mask)


def diversity(samples, mask):
    """L1 moyenne entre paires de propositions (B,n,3,H,W), dans le trou."""
    n = samples.shape[1]
    d = [l1_hole(samples[:, i], samples[:, j], mask)
         for i in range(n) for j in range(i + 1, n)]
    return torch.stack(d).mean(0) if d else torch.zeros(len(samples))


def make_lpips(device):
    """LPIPS sur l'image entière ; None si le paquet n'est pas installé."""
    try:
        import lpips
    except ImportError:
        return None
    net = lpips.LPIPS(net="alex", verbose=False).to(device)
    return lambda a, b: net(a, b).flatten().detach()
