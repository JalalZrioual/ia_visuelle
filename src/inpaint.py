"""Interface commune aux trois méthodes, utilisée par l'évaluation et la démo."""
import torch

from .baseline import diffusion_fill
from .masks import missing_codes
from .models import Generator, PixelCNN, VQVAE
from .utils import ckpt_dir, get_device


def build_vqvae(cfg):
    c = cfg["vqvae"]
    return VQVAE(c["base"], c["dim"], c["n_codes"], c["down"])


def build_pixelcnn(cfg):
    c = cfg["pixelcnn"]
    return PixelCNN(cfg["vqvae"]["n_codes"], c["channels"], c["layers"],
                    cfg["vqvae"]["down"], c["dropout"])


def load(model, cfg, name, device):
    path = ckpt_dir(cfg) / f"{name}.pt"
    if not path.exists():
        raise SystemExit(f"Modèle absent : {path}. Lancer d'abord l'entraînement.")
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


def composite(pred, x, mask):
    """Les pixels connus sont toujours conservés à l'identique."""
    return x * (1 - mask) + pred * mask


class Inpainter:
    def __init__(self, cfg, device=None):
        self.cfg, self.device = cfg, device or get_device()
        self.G = load(Generator(cfg["gan"]["base"]), cfg, "gan", self.device)
        self.vq = load(build_vqvae(cfg), cfg, "vqvae", self.device)
        self.prior = load(build_pixelcnn(cfg), cfg, "pixelcnn", self.device)

    def simple(self, x, mask):
        return composite(diffusion_fill(x, mask), x, mask)

    @torch.no_grad()
    def gan(self, x, mask):
        return composite(self.G(x, mask), x, mask)

    @torch.no_grad()
    def pixelcnn(self, x, mask, n=4, temperature=None, seed=0):
        """Renvoie (B, n, 3, H, W) : n propositions par image."""
        t = self.cfg["eval"]["temperature"] if temperature is None else temperature
        b = x.shape[0]
        filled = diffusion_fill(x, mask)  # l'encodeur ne voit jamais le vrai contenu
        idx = self.vq.encode(filled)
        miss = missing_codes(mask, self.vq.down)
        cond = self.prior.condition(x, mask)
        rep = lambda a: a.repeat_interleave(n, 0)
        g = torch.Generator(self.device).manual_seed(seed)
        codes = self.prior.complete(rep(idx), rep(miss), rep(cond), t, g)
        out = composite(self.vq.decode(codes), rep(x), rep(mask))
        return out.view(b, n, *x.shape[1:])

    @torch.no_grad()
    def vq_ceiling(self, x, mask):
        """Borne : décodage des VRAIS codes. Mesure la perte due au VQ-VAE seul."""
        return composite(self.vq.decode(self.vq.encode(x)), x, mask)
