# Mistral 5 Flash sur deux GB10

**Quantification EXL3 3,0 bpw réalisée par [MiaAI Lab](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw).** Le moteur P25 lit directement les 36 fichiers de poids publiés par MiaAI Lab. Les optimisations de ce dépôt portent sur TensorFold, les noyaux CUDA, la répartition des calculs et la réutilisation des préfixes.

## P25 7d · version actuelle

Sur deux GB10 avec le module MTP local, le serveur a traité **2 535 tokens/s** sur une entrée de 12 237 tokens et **2 524 tokens/s** sur 25 037 tokens, sans réutilisation de préfixe. Avec quatre clients et deux créneaux, il a traité **2 363 tokens/s** sur 49 958 tokens au total. L’attente moyenne avant le premier token était de 15,13 s et l’intervalle maximal entre événements de streaming de 0,99 s.

Le correctif `seed` permet de reproduire le test isolé. L’ordre d’arrivée des requêtes simultanées peut modifier le résultat. Le plafond optionnel de Nano reste désactivé. Les 16 paires de réponses sont identiques, mais ce plafond fait passer le débit de décodage de **44,72 à 43,44 tokens/s**. Les deux modes réussissent 10 des 12 exercices de justesse.

Sur les 6 536 positions comparées au MXFP4, l’accord du premier choix passe de 96,50 % en P24 à 96,36 % en P25 7d. La KL moyenne passe de 0,014779 à 0,017092. On ne peut pas garantir une qualité identique. Les [mesures P25](p25/README.md) utilisent des entrées différentes pour le débit. Le graphique historique reste limité à P24.

## Historique de P5.2 à P24

![Débit de préremplissage par version. Le quant de MiaAI Lab apparaît en orange à partir de P23.](.github/prefill.svg)

## Progression du débit

Sur les 11 mêmes requêtes, soit 117 379 tokens sans cache, le temps de préremplissage est passé de **149,98 à 70,92 secondes**. Les premiers gains ont été obtenus sur l’ancien quant local. P23 et P24 utilisent le quant de MiaAI Lab.

| Étape | Changement | Entrée en tok/s |
|---|---|---:|
| P5.2 | Mesure initiale | 783 |
| P6 V3 | Rééquilibrage des experts sur les deux GPU | 1 020 |
| P8 | Lecture commune des clés et valeurs | 1 111 |
| P9 | Regroupement des calculs des experts, +27,0 % sur P8 | 1 411 |
| P12 | Fusion des écritures et partage du travail de l’indexeur | 1 502 |
| P18 S | Quatre têtes d’attention par warp | 1 629 |
| P20 | Accumulation des contributions des experts dans un ordre fixe | 1 655 |
| P23 · MiaAI Lab | Prise en charge des projections EXL3 K5 | 1 633 |
| P24 · MiaAI Lab | Réorganisation des multiplications sur Tensor Cores pour le décodage | 1 655 |

À poids Mia identiques, le décodage de P24 gagne **2,75 % en français et 2,82 % en anglais et en Python** sur P23. Les huit sorties des quatre tests courts concordent. Les deux tests longs ont donné des textes différents. Le [journal des optimisations](CHANGELOG.md) distingue les mesures du moteur complet des mesures de noyaux isolés.

Les deux GPU travaillent sur chaque requête. Deux conversations peuvent rester en mémoire, avec 262 144 tokens chacune, génération comprise. Voir [les pistes de revue](REVIEW.md) et [les mesures de concurrence et de qualité](RESULTS.md).

## Relire les résultats sans matériel NVIDIA

```bash
git clone https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark.git
cd mistral-5-flash-nemochonk-422b-2x-spark
python3 -B tools/progress.py
python3 -B tools/replay.py
python3 -B p25/bench/replay.py
```

Le troisième script vérifie les résultats P25. Les deux premiers scripts recalculent les mesures C1, C2 et C4, le rejeu C4 sans cache et les moyennes de KL et d’accord top-1 et top-5. Les quatre clients C4 partagent les deux créneaux du moteur.

## Installer le moteur

Les [instructions détaillées](docs/INSTALL.md) donnent les prérequis, le transfert des exécutables et les commandes de démarrage. Il faut deux machines GB10 disponibles, reliées en RoCE, avec les bibliothèques CUDA, NCCL et ibverbs. Réserver au moins 160 Gio par nœud pour le modèle, en plus de la place nécessaire pour le téléchargement et la compilation.

1. Installer Zig 0.17.0, GCC, les en-têtes Linux et CUDA 13 sur la machine de compilation. Exécuter `bash p25/rebuild.sh`. Pour revenir à P24, utiliser `bash dual24/rebuild.sh` dans un répertoire de compilation distinct et changer `BUILD_DIR` sur les deux nœuds.
2. Cloner le dépôt sur l’autre machine. Copier les exécutables et le même fichier `AllOpt.cubin` sur les deux nœuds. Les rangs comparent leurs empreintes au démarrage.
3. Sur chaque hôte, copier `local.env.example` dans `local.env` et adapter les chemins, les interfaces et le numéro de rang. Les deux valeurs de `HEAD_IP` doivent désigner l’adresse du premier nœud sur le réseau de calcul. Réserver ce réseau aux deux machines, car le port de coordination 29500 écoute sur toutes les interfaces.
4. Exécuter `./serve.sh download` et `./serve.sh check` sur chaque hôte. Le premier vérifie les empreintes des fichiers. Le second contrôle la répartition des experts et la géométrie des tenseurs avant allocation GPU.
5. Lancer `./serve.sh` sur le rang 0 puis sur le rang 1 dans deux terminaux. L’API Chat Completions écoute localement sur `http://127.0.0.1:8888/v1` avec l’alias `dgx-spark`. La réflexion est active par défaut. Utiliser `enable_thinking=false` à la racine du JSON pour la désactiver.

**Le lancement public désactive MTP.** Le modèle principal est identique à celui des mesures, mais celles-ci utilisaient aussi six fichiers auxiliaires par rang et des masques locaux. Leur table de correspondance est disponible dans `tools/`. Le mode public a passé la compilation et les contrôles CPU. Il reste à le valider en inférence sur les deux GPU.

## Résultat P24 à examiner

En échantillonnage, le débit global passe de 21,62 à 33,69 tokens/s entre un et deux clients. En génération gloutonne, il baisse de 41,17 à 34,22 tokens/s. Le planificateur limite la spéculation à une séquence. La première expérience proposée consiste à vérifier trois propositions par flux pour tenir dans les huit lignes disponibles.
