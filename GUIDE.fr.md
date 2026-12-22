<h1 align="center">Mistral 5 Flash 422B sur 2× DGX Spark</h1>

<p align="center"><b>Recette v1.0</b> · Alexbob0 · TensorFold Q45 · <a href="README.md">English</a></p>

**Vision et sessions parallèles en expérimentation** · Merci à [@palmsnipe](https://github.com/palmsnipe) pour Pixtral réparti sur deux GPU, le déploiement Q45 à cache KV réparti, le MTP à huit flux et l’échantillonneur optimisé. Voir les [contributions et correctifs d’origine](experiments/pixtral/README.md).

![Débit en prose française à un, deux et quatre flux et préremplissage à froid sur trois longueurs, du premier relevé comparable à Q45](.github/recipe.fr.svg)

[Performances](#performances) · [Optimisations](#optimisations) · [Démarrage](#démarrage) · [Mesures](results/v1/README.md) · [Recette PDF](docs/Recette-v1.0.pdf) · [Graphique PNG](docs/recipe.fr.png)

**NemoChonk Flash 422B A24B Preview** tourne sur deux ASUS Ascent GX10, chacun équipé d’un NVIDIA GB10. Les deux GPU traitent chaque requête ensemble via RoCEv2. Le premier relevé de prose française donnait **25,99 tok/s** sur un flux. Q45 atteint **45,25 tok/s** sur la rédaction de P4 et **96,7 tok/s** au total sur quatre rapports simultanés.

- **Moteur** · TensorFold en Zig et CUDA, parallélisme tensoriel sur deux GPU, décodage spéculatif avec un pack MTP local séparé.
- **Poids** · [MiaAI Lab EXL3 3,0 bpw](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) sur 33 couches d’experts et [TTGAI MXFP4](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) sur les couches 5, 12 et 16.
- **API** · Chat Completions compatible OpenAI. Quatre requêtes se partagent 1 048 576 tokens de cache KV. Chaque réponse peut aller jusqu’à 262 144 tokens dans la limite du contexte disponible.

## Performances

### Décodage depuis le premier essai à un flux

<!-- initial -->

| Tâche | Départ · NCCL | P4 · RoCE | Actuel · Q45 |
|---|---:|---:|---:|
| Prose FR | 25,99 | 38,65 | **45,25** |
| Prose EN | 27,43 | 35,68 | **39,51** |
| Python · LRU + TTL | 39,56 | 47,00 | **52,08** |
| Refactorisation Python | 57,03 | 52,71 | **68,30** |
| Prose FR échantillonnée | — | 23,01 | **32,60** |

<!-- /initial -->

Débits en tokens de sortie par seconde. Le [premier relevé](results/history/README.md) couvre un seul flux. Nous avons rejoué une fois les [requêtes de P4](q45/p4-prompts.json) sur Q45 avec le même chronométrage serveur. Pour la refactorisation, le premier essai utilisait la génération directe et P4 la prédiction par n-grammes. La dernière ligne utilise `T=0,7` et `top_p=0,95`. Les autres utilisent `T=0`.

### Décodage en C1, C2 et C4

**C indique le nombre de requêtes simultanées.** Chaque flux a généré 192 tokens, réflexion désactivée et `T=0`. Q5 est la première version archivée avec les quatre tâches aux trois niveaux de concurrence. Le rapport en français et le module Python diffèrent de la rédaction et du cache LRU ci-dessus.

<!-- matrix -->

| Tâche | Charge | Total Q5 | Total Q45 | Écart | Par flux Q45 | TTFT Q45 |
|---|---:|---:|---:|---:|---:|---:|
| Prose FR | C1 | 41,1 | **48,6** | +18,2% | 48,6 | 283 ms |
| Prose FR | C2 | 61,6 | **74,1** | +20,3% | 38,7 | 297 ms |
| Prose FR | C4 | 87,7 | **96,7** | +10,3% | 26,1 | 509 ms |
| Python | C1 | 46,3 | **50,5** | +9,0% | 50,5 | 241 ms |
| Python | C2 | 56,3 | **72,2** | +28,3% | 38,5 | 153 ms |
| Python | C4 | 83,9 | **95,7** | +14,1% | 25,6 | 340 ms |
| JSON | C1 | 50,7 | **56,7** | +12,0% | 56,7 | 256 ms |
| JSON | C2 | 70,0 | **86,5** | +23,6% | 44,2 | 288 ms |
| JSON | C4 | 97,4 | **122,6** | +25,8% | 34,0 | 496 ms |
| Copie | C1 | 110,8 | **165,8** | +49,7% | 165,8 | 340 ms |
| Copie | C2 | 77,4 | **193,8** | +150,2% | 108,9 | 377 ms |
| Copie | C4 | 110,2 | **193,0** | +75,2% | 56,0 | 442 ms |

<!-- /matrix -->

Débits en tokens de sortie par seconde. Le total compte les tokens après le premier de chaque flux, du premier contenu reçu à la fermeture de la dernière réponse. Le débit par flux et le délai avant le premier contenu (TTFT) sont des médianes. Q5 a été mesuré une fois, Q45 trois fois. Les empreintes des requêtes et le volume de cache réutilisé correspondent pour chaque paire. C1 démarre à froid. C2 et C4 réutilisent environ la moitié des tokens d’entrée. [Méthode et calculs](results/v1/README.md)

### Préremplissage à froid du départ à aujourd’hui

Les cinq entrées de P4 ont été rejouées une fois par version, sans réutilisation de préfixe. Les débits mesurent les tokens d’entrée par seconde de calcul serveur. À **22 404 tokens**, le débit passe de **481,3 à 2 604,1 tok/s**.

<!-- prefill -->

| Tokens P4 | Tokens Q45 | P4 | Q45 | Gain | TTFT Q45 |
|---:|---:|---:|---:|---:|---:|
| 696 | 696 | 376,0 | **1 475,4** | 3,92× | 0,48 s |
| 2 802 | 2 802 | 519,6 | **2 322,3** | 4,47× | 1,21 s |
| 3 633 | 3 633 | 514,6 | **2 356,7** | 4,58× | 1,55 s |
| 11 878 | 11 878 | 486,5 | **2 266,6** | 4,66× | 5,26 s |
| 22 404 | 22 404 | 481,3 | **2 604,1** | 5,41× | 8,62 s |

<!-- /prefill -->

### Préremplissage à froid de 2K à 256K

À chaque palier, Q45 lit une nouvelle archive synthétique et doit restituer un code à six chiffres placé au début. Un essai par taille. Le TTFT inclut le traitement de la requête et la production du premier token.

<!-- ladder -->

| Cible | Tokens réels | Entrée tok/s | TTFT | Code exact |
|---|---:|---:|---:|---:|
| 2K | 2 092 | **2 218,5** | 0,95 s | ✓ |
| 4K | 4 140 | **2 112,8** | 1,96 s | ✓ |
| 8K | 8 236 | **2 258,4** | 3,65 s | ✓ |
| 16K | 16 428 | **2 624,7** | 6,26 s | ✓ |
| 32K | 32 812 | **2 335,0** | 14,05 s | ✓ |
| 64K | 65 580 | **2 651,2** | 24,74 s | ✓ |
| 128K | 131 116 | **2 527,3** | 51,89 s | ✓ |
| 256K | 262 188 | **2 294,1** | 114,30 s | ✓ |

<!-- /ladder -->

### Décodage avec échantillonnage

**Débit total / par flux** en tok/s, `T=0,6`, `top_p=0,95`, graine 423, réflexion désactivée. Un essai Q45 par case avec un numéro de mission différent. Le volume de cache réutilisé varie selon le lot. La copie reprend un texte fourni. En copie échantillonnée C4, un flux s’est terminé après un token. Le lot est exclu.

<!-- sample -->

| Tâche | C1 | C2 | C4 |
|---|---:|---:|---:|
| Prose FR | **35,5** / 35,5 | **66,5** / 35,0 | **91,8** / 25,6 |
| Python | **41,0** / 41,0 | **45,3** / 25,7 | **61,8** / 18,3 |
| JSON | **50,7** / 50,7 | **78,7** / 41,4 | **118,4** / 31,6 |
| Copie | **40,5** / 40,5 | **81,2** / 42,2 | — |

<!-- /sample -->

[Mesures par requête](results/v1/decode.csv) · [Temps par contexte](results/v1/context.csv) · [Rejouer les tests](results/v1/README.md) · [Anciens débits avec préremplissage inclus](results/q45/README.md)

## Optimisations

| Étape | Modification | Effet mesuré ou objectif |
|---|---|---|
| NCCL → RoCE | Transferts directs RoCEv2 pour les réductions et profondeur de prédiction adaptative. | La prose FR passe de 25,99 à 38,63–38,78 tok/s. |
| P4 → P5.2 | Passage de W1 en EXL3 K3, cache des projections et essais de préremplissage BF16 et FP8. | P4 fournit les premières mesures à froid du tableau précédent. |
| P6 → P8 | Rééquilibrage de 61 paires d’experts entre les GPU et partage des lectures KV entre têtes d’attention. | De 782,61 à 1 111,27 tok/s en entrée entre P5.2 et P8. |
| P9 → P12 | Regroupement de 64 routes au maximum par expert et répartition de l’indexation causale entre GPU. | 1 411,01 tok/s en P9 puis 1 502,20 en P12. |
| P13 → P20 | Fusion du résidu et de la normalisation, quatre têtes par warp et sommation dans l’ordre des routes. | 1 654,56 tok/s en entrée sur P20. |
| P22 → P24 | Adoption des poids EXL3 de MiaAI Lab puis suppression des calculs en double dans les petites projections K5. | KL moyen en baisse de 44,6 % sur P23. P24 accélère le décodage court de 2,2 à 2,8 % avec 8 réponses identiques sur 8. |
| P25 | Exécution simultanée de branches du réseau, préremplissage en précision mixte et réduction FP8. | 2 535 tok/s sur une requête distincte de 12 237 tokens. |
| Q1 → Q5 | Correction des échelles FP8, passage à quatre flux et insertion de petits blocs d’entrée pendant la génération. | Première série complète C1/C2/C4. |
| Q6 → Q26 | Sauvegarde près des modifications, vérification par lots et partage des préfixes entre flux. | Sur Q26, le partage ramène le temps de quatre requêtes apparentées de 42,43 à 11,65 s. |
| Q30 → Q41 | Entrelacement des lots mixtes, vérification parallèle des propositions échantillonnées, indexation FP8 et réduction W2. | Points de reprise rotatifs pour les longues conversations. |
| Q42 → Q44 | Remplacement des fenêtres fixes par un cache partagé, fusion de la décroissance et de bêta, passage de neuf à trois couches MXFP4. | Poids estimés de 78,554 à 75,064 Gio par GPU. |
| **Q45** | Sauvegarde des historiques actifs et contrôle sur les deux machines avant restauration. | 10 historiques sur 10 réutilisés dès le premier accès après redémarrage contrôlé. |

De P5.2 à P20, les débits portent sur [les onze mêmes entrées](results/prefill.csv), soit 117 379 tokens sans cache. Les autres étapes changent les poids, les requêtes ou le chronométrage. [Journal détaillé](CHANGELOG.md) · [Historique du décodage](.github/history-decode.fr.svg) · [Historique du préremplissage](.github/history-prefill.fr.svg)

### Qualité et limites

Sur 6 536 positions, Q45 retrouve **96,04 %** des premiers choix de la référence MXFP4 native, avec un **KL moyen de 0,017319**. Seules deux conversations sur 204 dépassent 2 048 tokens. Le test du code à six chiffres évalue uniquement la restitution. Les trois couches TTGAI retirent aussi des canaux de faible énergie. Le [prototype de compression Q46](experiments/q46/GPU.md), plus lent que Q45, reste expérimental.

[Qualité et redémarrage](results/q45/README.md) · [Étude des experts](experiments/q46/README.md) · [Rapport technique PDF](docs/Mistral-5-Flash-Q45.pdf)

## Démarrage

**Prérequis** · Deux GB10 Linux AArch64 reliés en RoCE direct, 115 Gio disponibles par machine au lancement, CUDA 13, NCCL 2, libibverbs et Zig 0.17.0. Les résultats utilisent un [pack MTP externe compatible](REVIEW.md#mtp-boundary-and-reproduction). Les poids et le pack sont séparés du dépôt. Avec le seul modèle EXL3 public, utiliser [P25](docs/INSTALL.md) sans MTP.

```bash
git clone --branch v1.0 https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark.git
cd mistral-5-flash-nemochonk-422b-2x-spark
python3 -B tools/check.py
bash q45/rebuild.sh
```

1. [Copier la compilation et configurer les deux machines](q45/README.md). Définir les chemins du modèle, du MTP, des couches TTGAI et des exécutables dans `local.env` sur chaque hôte.
2. Sur chaque hôte, exécuter `bash q45/run.sh prepare` une seule fois puis `bash q45/run.sh check`.
3. Lancer `bash q45/run.sh` sur le rang 0 puis immédiatement sur le rang 1. Sur le premier, vérifier `curl -fsS http://127.0.0.1:8888/health` et attendre quatre flux et `warming=false`.

La compilation publique a passé les tests CPU et les comparaisons des sections binaires. Les mesures utilisent un stockage réparti et un lanceur local. Le lanceur portable avec deux copies complètes reste à tester sur les deux machines.

### Réglages et dépannage

| Paramètre | Utilisation |
|---|---|
| `dgx-spark` | Alias du modèle pour `/v1/chat/completions`. Régler `enable_thinking=false` pour reproduire les essais. |
| `Q45_SESSIONS` | Répertoire NVMe privé facultatif. Chaque machine dispose de 16 Gio sur disque et de quatre banques RAM supplémentaires. |
| Tenseurs MTP absents | Vérifier les [manifestes par rang](q45/README.md) avant de démarrer. |
| TTFT anormalement faible | Contrôler les préfixes réutilisés et les autres requêtes dans `/v1/load` avant une mesure à froid. |

[Archives](results/README.md) · [Anciennes mesures](RESULTS.md) · [Revue](REVIEW.md) · [Quatre fenêtres fixes](q26/README.md) · [Wave 8](docs/WAVE8.md)

## Crédits

La présentation s’inspire de la [recette DeepSeek V4.1 Flash 1214 de MiaAI Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks). Les essais utilisent nos requêtes Mistral. [Crédits du moteur et du modèle](README.md#credits-and-source) · [Licence](LICENSE) · [Mentions](NOTICE) · [Contributions tierces](THIRD_PARTY_NOTICES.md)
