# Mistral 5 Flash sur deux DGX Spark

**NemoChonk Flash 422B A24B** · [MiaAI Lab EXL3](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) + [TTGAI MXFP4](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) · TensorFold Zig/CUDA

[Rapport complet en PDF](docs/Mistral-5-Flash-Q45.pdf) · [Version texte](docs/Q45.fr.md) · [Installation Q45](q45/README.md) · [Mesures](results/q45/README.md) · [Compactage des experts](experiments/q46/README.md) · [English](README.md)

Sur deux ASUS Ascent GX10 reliés en RoCE, Q45 a traité **100 056 tokens en 38,24 secondes** à froid. Après un arrêt avec sauvegarde, les dix projets de test ont retrouvé leur historique complet dès la première requête. Chaque réponse contenait exactement le code à six chiffres attendu.

![Trois essais distincts. Préremplissage en 70,92 s contre 149,98 s. Lot de quatre requêtes en 11,65 s contre 42,43 s. Dix reprises complètes après redémarrage contre six.](.github/milestones.fr.svg)

[Visuel PNG](docs/milestones.fr.png) · [Préremplissage](results/prefill.csv) · [Préfixes](results/q26/groups.csv) · [Redémarrage](results/q45/sessions.csv)

## Choisir une version

| Matériel et poids disponibles | Recette |
|---|---|
| Deux GB10 et le modèle public MiaAI Lab épinglé | [P25](docs/INSTALL.md), deux créneaux de 262 144 tokens, MTP désactivé par défaut |
| Même modèle et pack MTP auxiliaire compatible | [Q26](q26/README.md), quatre créneaux fixes avec partage des préfixes |
| Ensemble précédent et trois fichiers d’experts TTGAI | [Q45](q45/README.md), quatre créneaux, pool partagé, quatre banques en RAM et persistance NVMe en option |

Les mesures utilisent un pack MTP local. La version publique sans MTP a passé les contrôles de compilation et les tests CPU. Le dépôt ne contient ni poids, ni tokenizer, ni pack MTP.

## Q45 en chiffres

| Essai | Résultat |
|---|---:|
| Préremplissage à froid, 100 056 tokens | 2 616 tokens/s |
| Fin de requête modifiée, 99 984 tokens réutilisés sur 100 088 | 299 ms avant le premier contenu |
| Quatre clients à froid, 192 tokens de sortie chacun | 82,28 tokens/s en code échantillonné et 110,93 en JSON glouton, cumulés |
| Quatre clients, 50 % des entrées en cache | Médiane sur trois essais de 92,70 tokens/s en code et 118,47 en JSON |
| Dix projets après redémarrage | 240 360 tokens réutilisés, premier contenu en 243 à 380 ms |
| 6 536 positions comparées au MXFP4 natif | 96,04 % d’accord top‑1, KL moyenne de 0,017319 |

Les quatre créneaux partagent **1 048 576 tokens**. La plus longue entrée de cette série Q45 en comptait 100 088. L’évaluation de qualité inclut seulement deux conversations au-delà de 2 048 tokens. À nombre de tokens en cache identique, la mesure unique de Q44 dépasse les médianes de Q45. [Détail des 18 lots](results/q45/warm.csv).

Un arrêt coordonné enregistre les préfixes admissibles, de 16 384 à 147 456 tokens. Les deux rangs valident une copie avant de remplacer le contexte actif. Le test avec une copie manquante sur le second nœud a réussi à froid, puis en cache. Les [mesures et limites](results/q45/README.md) détaillent le protocole.

## Q46 sur CPU et GPU

Sur 99 dépôts publics apparentés, huit décrivent une variante qui retire les colonnes W2 entièrement nulles. Le décompte local donne **22 145 703 canaux nuls**, soit 16,76 %. Les trois largeurs fixes de Q45 imposent aussi d’écarter au moins 176 006 colonnes W2 non nulles.

Sur la couche 12, les deux alignements du [prototype CPU](experiments/q46/README.md) conservent les 786 432 valeurs calculées sur un vecteur. Avec un alignement à 32, le stockage théorique baisse de 19,03 et 36,53 Mio par rang pour cette couche. Le GPU utilise aussi des tables et des tampons temporaires.

Sur les [deux GB10](experiments/q46/GPU.md), quatre vecteurs par expert donnent un écart absolu maximal de 4,77 × 10⁻⁷ face au calcul natif en FP32. La meilleure variante compressée prend 167 à 169 µs par groupe de huit experts, contre 129 à 131 µs pour Q45. Elle reste expérimentale. La qualité des réponses et le débit du modèle complet en Q46 restent à évaluer.

## Archives

[Q26 en français](docs/Q26.fr.md) · [PDF](docs/Mistral-5-Flash-Q26.pdf) · [Décodage](.github/history-decode.fr.svg) · [Préremplissage](.github/history-prefill.fr.svg) · [Wave 8](docs/WAVE8.md)

## Graphiques complémentaires

[Temps avant le premier token](.github/p25.fr.svg) · [Débit HTTP](.github/throughput.fr.svg) · [Plafond MTP](.github/policy.fr.svg) · [Qualité](.github/quality.fr.svg) · [Wave 8](.github/wave8.fr.svg) · [Dix jalons historiques](.github/prefill.fr.svg)

## Relire les résultats sans matériel NVIDIA

```bash
git clone https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark.git
cd mistral-5-flash-nemochonk-422b-2x-spark
python3 -B tools/check.py
```

Cette commande utilise la bibliothèque standard de Python 3.10 ou plus récent. Elle recalcule les débits, vérifie les comparaisons de qualité et contrôle les graphiques en français et en anglais sans envoyer de requête à un serveur. Pour régénérer les figures à partir des données, exécuter `python3 -B tools/charts.py --write` puis `python3 -B tools/milestones.py --write`.
