# Fiche des modèles

- **Usage prévu :** proposer des hypothèses visuelles pour compléter des motifs de zellige, dans un cadre pédagogique.
- **Hors usage :** restauration réelle sans expert, authentification, datation, reconstitution d'un texte de manuscrit.
- **Entrée :** image RVB carrée (128 px, ou 64 px selon la configuration) et masque binaire.
- **Sortie :** diffusion et GAN, une image ; VQ-VAE + PixelCNN, plusieurs propositions. Les pixels connus ne changent jamais.
- **Données :** voir `data/README.md`. Aucun modèle pré-entraîné n'est utilisé (LPIPS sert seulement à l'évaluation).
- **Limites connues :** faible résolution ; motifs rares mal complétés ; détails lissés par le VQ-VAE ; symétries non garanties ; échantillonnage lent.
- **Performances :** préliminaires dans `results/cpu64/resume.md` ; principales à compléter depuis `results/zellige128/resume.md`.
