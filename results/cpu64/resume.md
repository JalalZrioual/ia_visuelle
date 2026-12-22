# Résultats (cpu64)

60 images de test, trous mesurés uniquement. Moyenne ± écart type entre images.

## Par taille du trou

| Taille du trou | Méthode | PSNR (dB) ↑ | SSIM ↑ | L1 ↓ | Diversité | s / image |
|---|---|---|---|---|---|---|
| 10% | Diffusion (simple) | 13.362 ± 3.113 | 0.335 ± 0.156 | 0.183 ± 0.062 | 0.000 ± 0.000 | 0.002 |
| 10% | GAN | 13.335 ± 2.723 | 0.371 ± 0.149 | 0.179 ± 0.054 | 0.000 ± 0.000 | 0.009 |
| 10% | VQ-VAE + PixelCNN | 11.795 ± 2.876 | 0.290 ± 0.127 | 0.211 ± 0.063 | 0.164 ± 0.059 | 1.867 |
| 10% | Plafond VQ-VAE (vrais codes) | 16.851 ± 3.062 | 0.676 ± 0.137 | 0.117 ± 0.040 | 0.000 ± 0.000 | 0.003 |
| 20% | Diffusion (simple) | 13.126 ± 2.877 | 0.292 ± 0.162 | 0.187 ± 0.058 | 0.000 ± 0.000 | 0.003 |
| 20% | GAN | 13.148 ± 2.684 | 0.334 ± 0.156 | 0.182 ± 0.051 | 0.000 ± 0.000 | 0.010 |
| 20% | VQ-VAE + PixelCNN | 11.497 ± 2.863 | 0.253 ± 0.130 | 0.219 ± 0.062 | 0.176 ± 0.064 | 2.009 |
| 20% | Plafond VQ-VAE (vrais codes) | 16.846 ± 3.051 | 0.665 ± 0.141 | 0.116 ± 0.039 | 0.000 ± 0.000 | 0.003 |
| 40% | Diffusion (simple) | 13.026 ± 2.838 | 0.245 ± 0.153 | 0.189 ± 0.057 | 0.000 ± 0.000 | 0.006 |
| 40% | GAN | 13.021 ± 2.727 | 0.288 ± 0.146 | 0.186 ± 0.052 | 0.000 ± 0.000 | 0.009 |
| 40% | VQ-VAE + PixelCNN | 11.323 ± 2.835 | 0.206 ± 0.116 | 0.223 ± 0.062 | 0.183 ± 0.063 | 1.941 |
| 40% | Plafond VQ-VAE (vrais codes) | 16.836 ± 3.039 | 0.648 ± 0.147 | 0.116 ± 0.039 | 0.000 ± 0.000 | 0.003 |

## Par forme du trou

| Forme du trou | Méthode | PSNR (dB) ↑ | SSIM ↑ | L1 ↓ | Diversité | s / image |
|---|---|---|---|---|---|---|
| carre | Diffusion (simple) | 12.904 ± 2.932 | 0.194 ± 0.081 | 0.194 ± 0.058 | 0.000 ± 0.000 | 0.004 |
| carre | GAN | 12.920 ± 2.793 | 0.254 ± 0.111 | 0.188 ± 0.053 | 0.000 ± 0.000 | 0.010 |
| carre | VQ-VAE + PixelCNN | 11.248 ± 2.910 | 0.177 ± 0.080 | 0.226 ± 0.064 | 0.187 ± 0.065 | 2.567 |
| carre | Plafond VQ-VAE (vrais codes) | 16.791 ± 3.068 | 0.634 ± 0.153 | 0.117 ± 0.040 | 0.000 ± 0.000 | 0.003 |
| irregulier | Diffusion (simple) | 13.834 ± 2.928 | 0.482 ± 0.101 | 0.169 ± 0.054 | 0.000 ± 0.000 | 0.004 |
| irregulier | GAN | 13.692 ± 2.441 | 0.491 ± 0.085 | 0.168 ± 0.044 | 0.000 ± 0.000 | 0.010 |
| irregulier | VQ-VAE + PixelCNN | 12.064 ± 2.677 | 0.395 ± 0.073 | 0.201 ± 0.055 | 0.151 ± 0.048 | 2.446 |
| irregulier | Plafond VQ-VAE (vrais codes) | 16.883 ± 2.991 | 0.722 ± 0.107 | 0.115 ± 0.039 | 0.000 ± 0.000 | 0.004 |
| central | Diffusion (simple) | 12.776 ± 2.872 | 0.196 ± 0.080 | 0.196 ± 0.061 | 0.000 ± 0.000 | 0.003 |
| central | GAN | 12.892 ± 2.817 | 0.248 ± 0.117 | 0.190 ± 0.056 | 0.000 ± 0.000 | 0.008 |
| central | VQ-VAE + PixelCNN | 11.302 ± 2.928 | 0.177 ± 0.081 | 0.226 ± 0.065 | 0.184 ± 0.066 | 0.804 |
| central | Plafond VQ-VAE (vrais codes) | 16.859 ± 3.093 | 0.634 ± 0.144 | 0.117 ± 0.039 | 0.000 ± 0.000 | 0.003 |

Le temps du PixelCNN couvre toutes les propositions. Le plafond VQ-VAE utilise la vraie image : c'est une borne de diagnostic, pas une méthode utilisable.
