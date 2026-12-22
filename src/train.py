"""Entraînement : python -m src.train {gan|vqvae|pixelcnn|all} --config ..."""
import argparse
import copy
import csv
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import load_split, random_batch, to_float
from .inpaint import build_pixelcnn, build_vqvae, composite, load
from .masks import missing_codes, random_masks
from .models import Discriminator, Generator
from .utils import ckpt_dir, get_device, load_config, results_dir, seed_all


class Trainer:
    """Journal CSV et sauvegarde du meilleur modèle selon la validation."""

    def __init__(self, cfg, name):
        self.cfg, self.name, self.rows, self.best = cfg, name, [], float("inf")
        self.t0 = time.time()
        self.every = max(1, cfg[name]["steps"] // 20)

    def due(self, step):
        return step % self.every == 0 or step == self.cfg[self.name]["steps"]

    def log(self, step, model, score, **vals):
        self.rows.append({"step": step, **{k: round(float(torch.as_tensor(v).detach()), 5) for k, v in vals.items()},
                          "secondes": round(time.time() - self.t0)})
        print(self.name, self.rows[-1], flush=True)
        if score < self.best:
            self.best = score
            torch.save(model.state_dict(), ckpt_dir(self.cfg) / f"{self.name}.pt")
        with open(results_dir(self.cfg) / f"log_{self.name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, self.rows[0].keys())
            w.writeheader()
            w.writerows(self.rows)


def setup(cfg):
    seed_all(cfg["seed"])
    dev, rng = get_device(), np.random.default_rng(cfg["seed"])
    train = load_split(cfg, "train")
    val = to_float(load_split(cfg, "val")[:64]).to(dev)
    vmask = random_masks(len(val), cfg["image_size"], np.random.default_rng(0)).to(dev)
    return dev, rng, train, val, vmask


def train_gan(cfg):
    dev, rng, train, val, vmask = setup(cfg)
    c, bs = cfg["gan"], cfg["batch_size"]
    G, D = Generator(c["base"]).to(dev), Discriminator(c["base"]).to(dev)
    ema = copy.deepcopy(G).eval()
    og = torch.optim.Adam(G.parameters(), c["lr"], betas=(0.5, 0.99))
    od = torch.optim.Adam(D.parameters(), c["lr"], betas=(0.5, 0.99))
    tr = Trainer(cfg, "gan")
    warm = c["steps"] // 10  # G apprend d'abord seul la reconstruction
    for step in range(1, c["steps"] + 1):
        x = random_batch(train, bs, rng).to(dev)
        m = random_masks(bs, cfg["image_size"], rng).to(dev)
        pred = G(x, m)
        fake = composite(pred, x, m)
        ld = torch.zeros(())
        if step > warm:
            ld = F.relu(1 - D(x, m)).mean() + F.relu(1 + D(fake.detach(), m)).mean()
            od.zero_grad(); ld.backward(); od.step()
        err = (pred - x).abs()
        lg = (c["l1_hole"] * (err * m).sum() / (3 * m.sum())
              + c["l1_known"] * (err * (1 - m)).sum() / (3 * (1 - m).sum()))
        if step > warm:
            lg = lg - c["adv"] * D(fake, m).mean()
        og.zero_grad(); lg.backward(); og.step()
        with torch.no_grad():
            for a, b in zip(ema.parameters(), G.parameters()):
                a.lerp_(b, 1 - min(0.999, step / (step + 10)))
        if tr.due(step):
            with torch.no_grad():
                v = ((ema(val, vmask) - val).abs() * vmask).sum() / (3 * vmask.sum())
            # La L1 favorise le flou : on garde le DERNIER modèle, pas le minimum de L1.
            tr.log(step, ema, -step, perte_G=lg, perte_D=ld, val_l1_trou=v)


def train_vqvae(cfg):
    dev, rng, train, val, _ = setup(cfg)
    c = cfg["vqvae"]
    net = build_vqvae(cfg).to(dev)
    opt = torch.optim.Adam(net.parameters(), c["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c["steps"])
    tr = Trainer(cfg, "vqvae")
    for step in range(1, c["steps"] + 1):
        x = random_batch(train, cfg["batch_size"], rng).to(dev)
        rec, _, commit = net(x)
        l1 = F.l1_loss(rec, x)
        opt.zero_grad(); (l1 + c["beta"] * commit).backward(); opt.step(); sched.step()
        if tr.due(step):
            net.eval()
            with torch.no_grad():
                r, idx, _ = net(val)
                v = F.l1_loss(r, val)
                p = torch.bincount(idx.flatten(), minlength=c["n_codes"]).float()
                p = p / p.sum()
                perp = torch.exp(-(p * (p + 1e-10).log()).sum())  # codes réellement utilisés
            net.train()
            tr.log(step, net, v.item(), train_l1=l1, val_l1=v, perplexite=perp)


def train_pixelcnn(cfg):
    dev, rng, train, val, vmask = setup(cfg)
    c, bs = cfg["pixelcnn"], cfg["batch_size"]
    vq = load(build_vqvae(cfg), cfg, "vqvae", dev)
    net = build_pixelcnn(cfg).to(dev)
    opt = torch.optim.AdamW(net.parameters(), c["lr"], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c["steps"])
    tr = Trainer(cfg, "pixelcnn")

    def loss_fn(x, m):
        with torch.no_grad():
            idx = vq.encode(x)
        miss = missing_codes(m, vq.down)
        logits = net(idx, net.condition(x, m))
        # La perte ne porte que sur les codes à compléter.
        return F.cross_entropy(logits.permute(0, 2, 3, 1)[miss], idx[miss])

    for step in range(1, c["steps"] + 1):
        x = random_batch(train, bs, rng).to(dev)
        m = random_masks(bs, cfg["image_size"], rng).to(dev)
        loss = loss_fn(x, m)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if tr.due(step):
            net.eval()
            with torch.no_grad():
                v = loss_fn(val, vmask)
            net.train()
            tr.log(step, net, v.item(), train_ce=loss, val_ce=v)


STAGES = {"gan": train_gan, "vqvae": train_vqvae, "pixelcnn": train_pixelcnn}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=[*STAGES, "all"])
    p.add_argument("--config", default="configs/zellige128.yaml")
    p.add_argument("--steps", type=int, help="remplace le nombre d'itérations")
    a = p.parse_args()
    cfg = load_config(a.config)
    for s in STAGES if a.stage == "all" else [a.stage]:
        if a.steps:
            cfg[s]["steps"] = a.steps
        STAGES[s](cfg)
    if torch.cuda.is_available():
        print(f"VRAM maximale : {torch.cuda.max_memory_allocated() / 2**30:.2f} Go")


if __name__ == "__main__":
    main()
