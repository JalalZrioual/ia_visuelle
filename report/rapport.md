# Restaurer le patrimoine par inpainting : trame du rapport

> Trame à compléter (6 à 8 pages). Les parties **[À compléter]** dépendent de l'entraînement sur les vrais zelliges et de votre analyse.

## 1. Introduction

Les zelliges perdent des tesselles, se fissurent et s'effacent. Nous étudions comment compléter numériquement une zone manquante. Le problème a plusieurs solutions acceptables : un même trou peut recevoir plusieurs motifs plausibles. Nous comparons donc deux méthodes à réponse unique et une méthode générative qui en propose plusieurs.

**Questions.** Quelle méthode complète le mieux ? Comment la qualité évolue-t-elle quand le trou passe de 10 à 40 % ? Les propositions multiples sont-elles vraiment différentes ?

## 2. Données

Jeu Moroccan Zellige (Kaggle), découpé en 70/15/15 par groupes de quasi-doublons. Augmentation : symétries et rotations de 90°.

Ce jeu contient 1 560 images : 983 zelliges marocains (`true`) et 577 carreaux d'autres styles (`false`). Seuls les 983 zelliges sont utilisés. Ils forment 877 groupes distincts, répartis en 688 images d'entraînement, 147 de validation et 148 de test. Certaines images portent un filigrane ou sont des dessins numériques.

**[À compléter]** exemples.

Les masques sont carrés, centraux ou irréguliers, et couvrent 10, 20 ou 40 % de l'image. À l'entraînement, leur surface varie de 8 à 45 %.

## 3. Méthodes

### 3.1 Diffusion
On cherche u tel que Δu = 0 dans le trou, avec les pixels connus comme conditions au bord. Le résultat est lisse : c'est notre référence minimale.

### 3.2 GAN
Le générateur est un U-Net à convolutions à porte : chaque couche apprend quels pixels sont fiables. Des convolutions dilatées élargissent le contexte. Le discriminateur PatchGAN juge des zones locales.

- Discriminateur : perte charnière `E[max(0, 1 − D(x))] + E[max(0, 1 + D(x̂))]`
- Générateur : `10 · L1(trou) + 1 · L1(connu) − 0,2 · E[D(x̂)]`

Sans la partie adverse, la L1 favorise la moyenne des solutions, donc le flou.

### 3.3 VQ-VAE + PixelCNN
**VQ-VAE.** L'encodeur réduit l'image de 128 × 128 à une grille de 32 × 32. Chaque vecteur est remplacé par le plus proche des 256 codes du dictionnaire. Perte : `L1(x, x̂) + 0,25 · ‖z − sg(e)‖²`, dictionnaire mis à jour par moyenne mobile.

**PixelCNN.** Il modélise `p(k) = ∏ p(kᵢ | k₁…kᵢ₋₁, image abîmée, masque)`. Deux piles, verticale et horizontale, évitent la « tache aveugle ». Un réseau de condition lui donne le contexte à droite et sous le trou, qu'un PixelCNN classique ne voit pas.

**Complétion.** (1) remplir provisoirement par diffusion ; (2) encoder ; (3) marquer les codes du trou et une marge d'une cellule ; (4) les tirer un par un ; (5) décoder et recoller les pixels connus.

## 4. Protocole

- Mesures dans le trou : PSNR, SSIM, L1. LPIPS sur l'image entière.
- Diversité : L1 moyenne entre paires de propositions.
- **Plafond VQ-VAE** : décodage des vrais codes. Il sépare les erreurs du VQ-VAE de celles du PixelCNN.
- Le PSNR récompense les solutions floues proches de la moyenne : une proposition nette mais différente de l'original est pénalisée. Il faut donc lire les chiffres avec les images.

**[À compléter]** matériel, durée d'entraînement, VRAM maximale.

## 5. Résultats

### 5.0 Expérience préliminaire (64 px, CPU)

Modèles réduits et entraînement court : 1 500 itérations pour le GAN, 2 500 pour le VQ-VAE et pour le PixelCNN. Test sur 60 images, avec 9 types de trou.

| Méthode | PSNR 10 % | PSNR 20 % | PSNR 40 % | SSIM 10 % | SSIM 20 % | SSIM 40 % |
|---|---|---|---|---|---|---|
| Diffusion (simple) | 13,36 | 13,13 | 13,03 | 0,335 | 0,292 | 0,245 |
| GAN | 13,34 | 13,15 | 13,02 | 0,371 | 0,334 | 0,288 |
| VQ-VAE + PixelCNN | 11,80 | 11,50 | 11,32 | 0,290 | 0,253 | 0,206 |
| *Plafond VQ-VAE (vrais codes)* | 16,85 | 16,85 | 16,84 | 0,676 | 0,665 | 0,648 |

Les écarts types entre images sont d'environ 3 dB en PSNR et 0,15 en SSIM (voir `results/cpu64/resume.md`).

**Lecture.** (1) Le GAN et la diffusion ont le même PSNR, mais le GAN a un meilleur SSIM : la diffusion produit un aplat, le GAN une texture. (2) Le PixelCNN a les scores les plus bas. Le plafond VQ-VAE est environ 5 dB au-dessus : l'essentiel de l'écart vient donc du choix des codes, pas de leur décodage. (3) Le plafond lui-même n'atteint que 16,8 dB : le dictionnaire perd déjà beaucoup de détails à 64 px. (4) Agrandir le trou de 10 à 40 % coûte peu en PSNR (0,3 à 0,5 dB), mais environ 0,08 à 0,09 en SSIM.

**Échecs visibles.** Le PixelCNN introduit des taches colorées dans des zelliges gris ou noir et blanc. Le GAN ajoute une trame répétitive et une teinte rose. La symétrie autour d'un centre masqué n'est jamais retrouvée.

### 5.1 Expérience principale (128 px, GPU)

**[À compléter]** tableaux de `results/zellige128/resume.md`.

### 5.2 Effet de la taille du trou
**[À compléter]** `effet_taille.png` et commentaire.

### 5.3 Effet de la forme du masque
**[À compléter]**

### 5.4 Exemples et propositions multiples
**[À compléter]** `exemples.png`, `propositions.png`.

### 5.5 Cas d'échec
**[À compléter]** au moins trois exemples expliqués.

## 6. Discussion et limites

Points à discuter : écart entre PixelCNN et plafond VQ-VAE ; stabilité du GAN ; lien entre température et diversité ; coût de l'échantillonnage ; petite taille du jeu ; absence d'évaluation par un expert. Pistes : perte perceptuelle pour le VQ-VAE, exploitation explicite des symétries.

## 7. Éthique
Voir `docs/ethique.md`.

## 8. Conclusion
**[À compléter]**

## Références

1. van den Oord, Vinyals, Kavukcuoglu. *Neural Discrete Representation Learning*. NeurIPS 2017.
2. van den Oord et al. *Conditional Image Generation with PixelCNN Decoders*. NeurIPS 2016.
3. Pathak et al. *Context Encoders: Feature Learning by Inpainting*. CVPR 2016.
4. Isola et al. *Image-to-Image Translation with Conditional Adversarial Networks*. CVPR 2017.
5. Yu et al. *Free-Form Image Inpainting with Gated Convolution*. ICCV 2019.
6. Peng et al. *Generating Diverse Structure for Image Inpainting with Hierarchical VQ-VAE*. CVPR 2021.
7. Zhang et al. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*. CVPR 2018.
