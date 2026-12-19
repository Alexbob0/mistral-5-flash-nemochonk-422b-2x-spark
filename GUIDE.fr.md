# Mistral 5 Flash sur deux GB10

Le moteur P24 utilise le quant [NemoChonk 422B A24B EXL3 3,0 bpw de Mia](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw). Les deux GPU travaillent sur chaque requête. Deux conversations peuvent rester en mémoire, avec 262 144 tokens chacune, génération comprise.

Pour partager le travail avec Mia, commencer par [les questions de revue](REVIEW.md) et [les mesures](RESULTS.md). Le dépôt contient les sources Zig et CUDA, les différences de code, les essais de cache et les mesures de divergence par position. Aucun poids ni historique d’agent n’est inclus.

## Relire les résultats sans matériel NVIDIA

```bash
git clone https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark.git
cd mistral-5-flash-nemochonk-422b-2x-spark
python3 -B tools/replay.py
```

Le script recalcule les mesures C1, C2 et C4, le rejeu C4 sans cache et les moyennes de KL et d’accord top-1 et top-5. Les quatre clients C4 partagent les deux créneaux du moteur.

## Installer le moteur

Les [instructions détaillées](README.md) donnent les prérequis, le transfert des exécutables et les commandes de démarrage. Il faut deux machines GB10 disponibles, reliées en RoCE, avec les bibliothèques CUDA, NCCL et ibverbs. Réserver au moins 160 Gio par nœud pour le modèle, en plus de la place nécessaire pour le téléchargement et la compilation.

1. Installer Zig 0.17.0, GCC, les en-têtes Linux et CUDA 13 sur la machine de compilation. Exécuter `bash dual24/rebuild.sh`.
2. Cloner le dépôt sur l’autre machine. Copier les exécutables et le même fichier `AllOpt.cubin` sur les deux nœuds. Les rangs comparent leurs empreintes au démarrage.
3. Sur chaque hôte, copier `local.env.example` dans `local.env` et adapter les chemins, les interfaces et le numéro de rang. Les deux valeurs de `HEAD_IP` doivent désigner l’adresse du premier nœud sur le réseau de calcul. Réserver ce réseau aux deux machines, car le port de coordination 29500 écoute sur toutes les interfaces.
4. Exécuter `./serve.sh download` et `./serve.sh check` sur chaque hôte. Le premier vérifie les empreintes des fichiers. Le second contrôle la répartition des experts et la géométrie des tenseurs avant allocation GPU.
5. Lancer `./serve.sh` sur le rang 0 puis sur le rang 1 dans deux terminaux. L’API Chat Completions écoute localement sur `http://127.0.0.1:8888/v1` avec l’alias `dgx-spark`. La réflexion est active par défaut. Utiliser `enable_thinking=false` à la racine du JSON pour la désactiver.

**Le lancement public désactive MTP.** Le modèle principal est identique à celui des mesures, mais celles-ci utilisaient aussi six fichiers auxiliaires par rang et des masques locaux. Leur table de correspondance est disponible dans `tools/`. Le mode public a passé la compilation et les contrôles CPU. Il reste à le valider en inférence sur les deux GPU.

## Résultat à examiner

En échantillonnage, le débit global passe de 21,62 à 33,69 tokens/s entre un et deux clients. En génération gloutonne, il baisse de 41,17 à 34,22 tokens/s. Le planificateur limite la spéculation à une séquence. La première expérience proposée consiste à vérifier trois propositions par flux pour tenir dans les huit lignes disponibles.
