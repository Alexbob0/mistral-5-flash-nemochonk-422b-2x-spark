# Mistral 5 Flash sur deux GB10

**Quantification EXL3 3,0 bpw réalisée par [MiaAI Lab](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw).** Le moteur P25 lit directement les 36 fichiers de poids publiés par MiaAI Lab. Les optimisations de ce dépôt portent sur TensorFold, les noyaux CUDA, la répartition des calculs et la réutilisation des préfixes.

[Installation](docs/INSTALL.md) · [Données de mesure](results/README.md) · [Étude de la wave 8](docs/WAVE8.md) · [English](README.md)

## Q26 · quatre agents sur deux GB10

**Quatre contextes indépendants de 262 144 tokens chacun.** Les quatre agents lisent la même archive avec des fins différentes en 11,65 s avec partage du préfixe, contre 42,43 s sans partage. Le même moteur Q26 a produit les quatre numéros attendus dans les deux cas. Un passage par réglage. Le module MTP externe est obligatoire pour Q26. P25 reste disponible pour les poids publics seuls.

[Rapport complet](docs/Q26.fr.md) · [Télécharger le PDF](docs/Mistral-5-Flash-Q26.pdf) · [Sources Q26](q26/README.md) · [Mesures](results/q26/README.md)

## Du premier essai MXFP4 à P25

Les premiers essais sur les deux GB10 combinaient **W1 en MXFP4 et W2 en EXL3 K3**. La première mesure de décodage en français atteint **25,99 tokens/s** avec NCCL et MTP fixe. Le premier préremplissage documenté à cette longueur atteint **486,5 tokens/s** sur 11 878 tokens avec P4. Les deux valeurs viennent de passages distincts.

Chaque bloc numéroté correspond à un protocole. Les réponses de 8 à 10 tokens après une longue entrée sont séparées des générations de 128 tokens. Les étapes P15, P19 et P21 ont uniquement des mesures de noyaux isolés. Aucun débit global ne leur a été attribué.

[Décodage en grand](.github/history-decode.fr.svg) · [Préremplissage en grand](.github/history-prefill.fr.svg) · [Données et calculs](results/history/README.md)

### Décodage

![Débit en sortie de MXFP4 avec NCCL à P25 avec correction de la graine](.github/history-decode.fr.svg)

### Préremplissage

![Débit en entrée de P4 MXFP4 à P25 et à la wave 8. Les astérisques indiquent les recherches échouées.](.github/history-prefill.fr.svg)

## P25 7d · deux créneaux

**Les débits mesurés incluent un module MTP local.** Le lancement public désactive MTP par défaut. Le débit GPU de cette configuration reste à mesurer.

Sur deux GB10 avec le module MTP local, le serveur a traité **2 535 tokens/s** sur une entrée de 12 237 tokens et **2 524 tokens/s** sur 25 037 tokens, sans réutilisation de préfixe. Avec quatre clients et deux créneaux, il a traité **2 363 tokens/s** sur 49 958 tokens au total. L’attente moyenne avant le premier token était de 15,13 s et l’intervalle maximal entre événements de streaming de 0,99 s.

## Un ou deux clients

Sur les quatre tâches courtes, les deux clients produisent ensemble **52,24 tokens/s** en génération gloutonne et **48,30 tokens/s** avec échantillonnage. Un seul client atteint respectivement 40,10 et 34,50 tokens/s. Chaque configuration a produit 512 tokens en un passage avant le correctif de graine. Le calcul inclut l’attente et le traitement de l’entrée.

## Décodage avec préfixe en cache

Ce test distinct mesure les 127 tokens qui suivent le premier dans chaque réponse. Le correctif `seed` permet de reproduire le test isolé. L’ordre d’arrivée des requêtes simultanées peut modifier le résultat. Le plafond optionnel de Nano reste désactivé. Les 16 paires de réponses sont identiques, mais ce plafond fait passer le débit de décodage de **44,72 à 43,44 tokens/s**. Les deux modes réussissent 10 des 12 exercices de justesse.

## Qualité et limite du test

Sur les 6 536 positions comparées au MXFP4, l’accord du premier choix passe de 96,50 % en P24 à 96,36 % en P25 7d. La KL moyenne passe de 0,014779 à 0,017092. On ne peut pas garantir une qualité identique. Les [mesures P25](p25/README.md) utilisent des entrées différentes pour le débit. La série à onze requêtes s’arrête à P24.

## Wave 8 · essai de cache compact

**P25 reste la version proposée.** Le cache compact des couches 12 et 16 mobilise environ 3,45 Gio de plus par machine. Sur le même bloc de 12 288 tokens, il gagne cinq paires sur six. Le débit calculé sur le temps médian progresse de 0,48 %, tandis que celui calculé sur la durée totale baisse de 2,36 %. Les deux ralentissements restent inclus. Ce test interne exclut le temps d’accès HTTP et la construction du cache.

Le premier choix diffère de P25 sur 163 des 6 536 positions imposées. Il s’agit d’écarts entre tokens, sans indication directe sur la justesse des réponses. L’intervalle à 95 % de la variation de KL face au MXFP4 inclut zéro. Seules 93 positions proviennent de deux entrées longues. [Méthode et limites](docs/WAVE8.md) · [Données par paire](results/wave8/trials.csv)

## Historique de P5.2 à P24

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

## Graphiques complémentaires

[Temps avant le premier token](.github/p25.fr.svg) · [Débit HTTP](.github/throughput.fr.svg) · [Plafond MTP](.github/policy.fr.svg) · [Qualité](.github/quality.fr.svg) · [Wave 8](.github/wave8.fr.svg) · [Dix jalons historiques](.github/prefill.fr.svg)

## Relire les résultats sans matériel NVIDIA

```bash
git clone https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark.git
cd mistral-5-flash-nemochonk-422b-2x-spark
python3 -B tools/check.py
```

Cette commande utilise la bibliothèque standard de Python 3.10 ou plus récent. Elle recalcule les débits, vérifie les comparaisons de qualité et contrôle les graphiques en français et en anglais sans envoyer de requête à un serveur. Pour régénérer les figures à partir des données, exécuter `python3 -B tools/charts.py --write`.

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
