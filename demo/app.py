"""Démo : charger une image, peindre la zone abîmée, obtenir quatre propositions.

    python demo/app.py --config configs/zellige128.yaml      -> http://localhost:7860
Aucune dépendance web : serveur de la bibliothèque standard.
"""
import argparse
import base64
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_rgb, to_float  # noqa: E402
from src.inpaint import Inpainter  # noqa: E402
from src.utils import load_config, to_uint8  # noqa: E402

PAGE = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
MAX_BYTES = 15_000_000
LOCK = threading.Lock()  # un seul calcul à la fois


def from_url(s):
    return Image.open(io.BytesIO(base64.b64decode(s.split(",", 1)[-1])))


def to_url(t):
    buf = io.BytesIO()
    Image.fromarray(to_uint8(t)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def restore(inp, data):
    size = inp.cfg["image_size"]
    img = np.asarray(load_rgb(from_url(data["image"]), size)).copy()
    x = to_float(torch.from_numpy(img).permute(2, 0, 1))[None].to(inp.device)
    alpha = from_url(data["mask"]).convert("RGBA").getchannel("A").resize((size, size), Image.BOX)
    m = torch.from_numpy((np.asarray(alpha) > 20).astype(np.float32))[None, None].to(inp.device)
    share = m.mean().item()
    if share == 0:
        raise ValueError("Peignez d'abord la zone à restaurer.")
    if share > 0.6:
        raise ValueError("La zone couvre plus de 60 % de l'image : réduisez-la.")
    t0 = time.time()
    props = inp.pixelcnn(x, m, 4, float(data.get("temperature", 0.9)), int(data.get("seed", 0)))[0]
    return {"propositions": [to_url(p) for p in props], "simple": to_url(inp.simple(x, m)[0]),
            "gan": to_url(inp.gan(x, m)[0]), "surface": share, "secondes": time.time() - t0}


def make_server(cfg, port):
    inp = Inpainter(cfg)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body, kind="application/json"):
            body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?")[0] == "/":
                self.reply(200, PAGE.replace("{{MODELE}}", cfg["name"]), "text/html")
            else:
                self.reply(404, "{}")

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > MAX_BYTES:
                    raise ValueError("Image trop lourde.")
                data = json.loads(self.rfile.read(n))
                with LOCK:
                    self.reply(200, json.dumps(restore(inp, data)))
            except (ValueError, KeyError, OSError) as e:
                self.reply(400, json.dumps({"erreur": str(e)}))

        def log_message(self, *a):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/zellige128.yaml")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    server = make_server(load_config(a.config), a.port)
    print(f"Démo : http://localhost:{a.port}", flush=True)
    server.serve_forever()
