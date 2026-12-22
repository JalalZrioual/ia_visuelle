# Restaurer le patrimoine par inpainting

Le modèle reçoit une image de zellige abîmée et propose plusieurs façons cohérentes de compléter la zone manquante.

| Méthode | Principe | Propositions |
|---|---|---|
| Diffusion (simple) | Les couleurs du bord se propagent dans le trou (équation de Laplace) | 1 |
| GAN | U-Net à convolutions à porte contre un discriminateur PatchGAN | 1 |
| VQ-VAE + PixelCNN | L'image devient une grille de codes ; les codes manquants sont tirés un par un | plusieurs |

## Installation

```
pip install -r requirements.txt
python data/download.py
```

## Lancement

```
python -m src.train all --config configs/zellige128.yaml
python -m src.evaluate --config configs/zellige128.yaml   # --figures-only : refaire les figures sans recalculer
python demo/app.py --config configs/zellige128.yaml
```

La démo s'ouvre sur http://localhost:7860. Sur Colab ou Kaggle, suivre `notebooks/01` à `05`.

| Configuration | Usage |
|---|---|
| `zellige128.yaml` | Expérience principale, 128 × 128, GPU |
| `cpu64.yaml` | Vrai jeu de données, 64 × 64, sans GPU |
| `synthetique64.yaml` | Test technique sur motifs procéduraux (`python data/make_synthetic.py`) |

## Résultats principaux

**Résultats de l'expérience principale (128 px, GPU) : à compléter avec `results/zellige128/resume.md`.**

### Résultats préliminaires (64 px, entraînement court sur CPU)

60 images de test, mesures dans le trou uniquement.

| Méthode | PSNR 10 % | PSNR 20 % | PSNR 40 % | SSIM 10 % | SSIM 20 % | SSIM 40 % |
|---|---|---|---|---|---|---|
| Diffusion (simple) | 13,36 | 13,13 | 13,03 | 0,335 | 0,292 | 0,245 |
| GAN | 13,34 | 13,15 | 13,02 | 0,371 | 0,334 | 0,288 |
| VQ-VAE + PixelCNN | 11,80 | 11,50 | 11,32 | 0,290 | 0,253 | 0,206 |
| *Plafond VQ-VAE (vrais codes)* | 16,85 | 16,85 | 16,84 | 0,676 | 0,665 | 0,648 |

- Le GAN égale la diffusion en PSNR et la dépasse en SSIM : il recrée une texture.
- Le PixelCNN est derrière sur ces mesures. Il propose des solutions variées, mais ses couleurs et sa géométrie suivent encore mal le motif.
- Aucune méthode ne reconstruit la géométrie d'un zellige à ce stade.

![Effet de la taille](results/cpu64/effet_taille.png)
![Exemples](results/cpu64/exemples.png)

## Organisation

- `src/` : `data`, `masks`, `baseline`, `models`, `train`, `inpaint`, `metrics`, `evaluate`
- `tests/` : `python -m pytest`
- `configs/`, `data/`, `notebooks/`, `results/`, `demo/`, `report/`, `docs/`

## Choix méthodologiques

- Découpage 70/15/15 avec les quasi-doublons gardés ensemble.
- Mesures limitées au trou : sur l'image entière, les pixels connus gonfleraient les scores.
- Les codes voisins du trou sont aussi régénérés, car l'encodeur les a calculés en voyant le trou.
- Le PixelCNN reçoit l'image abîmée entière en condition, sinon il ignorerait le bas et la droite du trou.
- Les scores du PixelCNN sont la moyenne des quatre propositions, jamais la meilleure.

## Équipe

| Membre | Contribution |
|---|---|
| À compléter | |
