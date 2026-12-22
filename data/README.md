# Fiche des données

| | |
|---|---|
| Nom | Moroccan Zellige |
| Source | https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige |
| Taille | 37,5 Mo, 1 560 images JPEG de 256 × 256 |
| Licence affichée par Kaggle | Open Database License (base), Database Contents License (contenu) |
| Téléchargement | `python data/download.py`, vers `data/raw/` (ignoré par Git) |

`sources.csv` est créé par le script : fichier, auteur, URL, licence.

**Contenu.** Le jeu a deux classes. `true` : 983 zelliges marocains. `false` : 577 carreaux d'autres styles, de type azulejo. Seule la classe `true` est utilisée (`only_folder` dans les configurations). On obtient un peu moins que les 1 000 images conseillées, mais un domaine cohérent.

**Limites.** Certaines images portent un filigrane de banque d'images et quelques-unes sont des dessins numériques, pas des photos. Kaggle indique le déposant du jeu, pas le photographe de chaque image. L'auteur individuel et ses droits restent donc à vérifier.

**Préparation :** recadrage carré central, redimensionnement, regroupement des quasi-doublons par corrélation de vignettes 16 × 16 (rotations de 90° et symétries comprises, mais pas les recadrages), soit 877 groupes pour 983 images, puis découpage figé dans `results/<config>/splits.json`.

**Complément possible :** ajouter dans `data/raw/` des images de Wikimedia Commons et une ligne par image dans `sources.csv`.

`make_synthetic.py` dessine des motifs géométriques servant uniquement à tester le code.
