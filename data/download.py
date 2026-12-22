"""Télécharge le jeu Moroccan Zellige (Kaggle, ~37,5 Mo) dans data/raw/.

    python data/download.py

Seules les images de l'archive sont extraites. Écrit aussi data/sources.csv :
fichier, auteur, URL et licence de chaque image.
"""
import csv
import tempfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLUG = "anassiguedmi/moroccan-zellige"
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    dst = (HERE / "raw").resolve()
    dst.mkdir(exist_ok=True)
    names = []
    with tempfile.TemporaryFile() as tmp:
        with urllib.request.urlopen(f"https://www.kaggle.com/api/v1/datasets/download/{SLUG}", timeout=60) as r:
            while chunk := r.read(1 << 20):
                tmp.write(chunk)
        with zipfile.ZipFile(tmp) as z:
            for info in z.infolist():
                q = (dst / info.filename).resolve()
                if q.suffix.lower() in EXT and q.is_relative_to(dst):
                    q.parent.mkdir(parents=True, exist_ok=True)
                    q.write_bytes(z.read(info))
                    names.append(q.relative_to(dst).as_posix())
    with open(HERE / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fichier", "auteur", "url", "licence"])
        for n in sorted(names):
            w.writerow([n, "anassiguedmi (déposant Kaggle)",
                        f"https://www.kaggle.com/datasets/{SLUG}", "ODbL / Database Contents License"])
    print(f"{len(names)} images dans {dst}")


if __name__ == "__main__":
    main()
