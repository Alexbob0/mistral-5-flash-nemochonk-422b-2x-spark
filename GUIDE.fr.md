# Mistral 5 Flash 422B sur deux DGX Spark

**Version 1.1** · [English](README.md) · [Installation](recipe/README.md) · [Mesures et données](results/v1.1/README.md) · [Fiche PDF](docs/Flash-1.1-FR.pdf)

La version 1.1 traite du texte et des images avec [NemoChonk Flash 422B A24B Preview de Mistral](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview). Les essais utilisent deux ASUS Ascent GX10 équipés de puces NVIDIA GB10 reliées en RoCEv2. Chaque requête mobilise les deux machines. L’API Chat Completions compatible OpenAI accepte **quatre sessions simultanées de 524 288 tokens chacune**. Entrée et sortie se partagent cet espace, avec un plafond de 262 144 tokens générés par réponse.

**Merci à [@palmsnipe](https://github.com/palmsnipe)** pour [la répartition de Pixtral entre les GPU, l’injection des images, la passerelle et le partage du cache](https://github.com/palmsnipe/NemoChonk-Flash-422B-2x-DGX-Sparks/tree/148366a35ff62bedf7f9d43f4a329c746b5fc242). La version 1.1 ajoute la réutilisation des projections lorsque les pixels reçus par le modèle restent identiques.

![Capture de 896 pixels déjà traitée puis réencodée sans perte. Délai médian avant le premier fragment de 763,4 ms avant et 9,1 ms avec le cache.](docs/Flash-1.1-FR.png)

## Ce que change la version 1.1

* **Captures d’écran.** Un agent peut renvoyer le même écran dans un fichier différent. La passerelle vérifie la grille et les pixels RVB après normalisation. Sur une capture de 896 pixels déjà traitée, la même question reçoit un premier fragment en **9,1 ms** en médiane, réutilisation du prompt comprise. Une nouvelle image nécessite toujours un encodage.
* **Conversations longues.** Les deux machines se répartissent le cache d’attention. Si la persistance est activée, chaque nœud conserve sa partie des sessions texte éligibles sur SSD. La restauration d’un prompt de 81 920 tokens a pris **447 ms** jusqu’au premier fragment. Les prompts avec images restent exclus de la sauvegarde sur disque.
* **Édition de fichiers.** Pour un client qui utilise déjà une température nulle, fournir le texte d’origine dans [le champ facultatif prediction](recipe/edit.py) a accéléré la génération de **11,8 % en Python** et de **25,8 % en JSON**. Les 16 paires de réponses sont identiques. Les essais portent sur de petites modifications ciblées.

## Performances

Débit effectif en tokens d’entrée par seconde, modèle chargé et aucun token récupéré en cache. On mesure le délai entre l’envoi et le premier fragment. Les essais de l’API publiée sont lancés depuis le nœud principal.

| Tokens d’entrée | Moteur privé | API publiée | Essais privé / API |
|---:|---:|---:|---:|
| 2 048 | 1 766 | 2 023 | 8 / 1 |
| 81 920 | 2 506 | 2 517 | 8 / 1 |
| 131 072 | 2 423 | 2 448 | 8 / 1 |
| 262 144 | 2 246 | 2 090 | 2 / 2 |

**À 256K, le débit médian baisse de 7 %** sur les deux mêmes documents après ouverture du service. La cause reste à confirmer. Les autres lignes comparent des séries de tailles différentes. En génération à un seul flux, après réutilisation du prompt et à température zéro, les médianes atteignent 41,2 tok/s en Python, 43,6 en prose et 60,0 en JSON.

## Démarrage

La [procédure d’installation](recipe/README.md) détaille les prérequis, la préparation des poids et le lancement. **La configuration mesurée exige un pack MTP externe compatible pour chaque machine.** Les poids, le tokenizer et les binaires compilés restent séparés du dépôt. [Une configuration texte](docs/INSTALL.md) fonctionne avec le seul modèle public.

```bash
git clone --branch v1.1 https://github.com/Alexbob0/mistral-5-flash-nemochonk-422b-2x-spark.git
cd mistral-5-flash-nemochonk-422b-2x-spark
python3 -B results/v1.1/check.py
python3 -B recipe/vision/unit.py  # nécessite Pillow
bash recipe/rebuild.sh            # nécessite Zig et CUDA
```

Les poids et la quantification restent identiques dans le comparatif de vision. Les contrôles portent sur les tâches mesurées. Ils ne prouvent pas une équivalence universelle avec le modèle d’origine.

[Contributeurs](README.md#credits-and-source) · [Historique des mesures](GUIDE-v1.0.fr.md) · [Licence](LICENSE) · [Attributions](THIRD_PARTY_NOTICES.md)
