# MembraneAI – défi 1.11 : pipeline U-Net + clDice

Code prêt à copier dans le dépôt (`membraneai/`, `notebooks/02_unet_cldice_colab.ipynb`).

## Ce que fait le code
- **Données** (`membraneai/data.py`) : lit les TIF NOMAD, les masques des organisateurs (`*_Basallamina.tif`, tracé coloré ou différence avec l'image brute), les masques de l'équipe (PNG) et des paires de crops. Met TEM (15,61 nm/px) et SBF-SEM (7 nm/px) à la même échelle (14 nm/px par défaut).
- **Modèle** (`engine.py`) : U-Net `segmentation_models_pytorch`, encodeur EfficientNet-B3 ImageNet, entrée 1 canal, tuiles 512 centrées surtout sur la membrane, augmentations.
- **Perte** (`losses.py`) : (Dice + BCE) puis + soft-clDice (Shit et al. 2021) après 3 époques.
- **Évaluation** (`metrics.py`) : Dice, IoU, clDice par image de validation, comparés au filtre de crêtes du notebook 01.
- **Quantification** : épaisseur (moyenne, médiane, p10, p90, CV), longueur, continuité, nombre et taille des interruptions, en nm et µm.
- **Inférence** : fenêtre glissante avec recouvrement, TTA par retournements, masques PNG + superpositions + `quantification.csv`.

## Commandes
```
python -m membraneai.cli check   --data DATA --out runs/check            # voir runs/check/mask_preview.png
python -m membraneai.cli train   --data DATA --out runs/unet1 --epochs 40
python -m membraneai.cli predict --data DATA --ckpt runs/unet1/best.pt --out runs/unet1/pred
```
Test sans données : `python tests/make_synthetic.py /tmp/synth` puis les mêmes commandes avec `--data /tmp/synth --weights none`.

## Revue et rapport par Claude

Après `predict`, la commande `review` ajoute une couche Claude :

- **Revue :** Claude regarde chaque overlay (image brute à gauche, masque prédit à droite) avec ses mesures, et signale le collagène pris pour la lame basale, les segments manqués et les coupures artificielles. Sortie : `claude_review.csv` (verdict, confiance, fiabilité de la quantification).
- **Rapport :** Claude rédige, à partir de `quantification.csv`, de la revue et des scores de validation, une interprétation biologique prudente pour le résumé de 1 à 2 pages. Sortie : `claude_report.md`. Il n'utilise que les chiffres fournis.

```bash
# Simulation (par défaut) : prépare les requêtes, aucun appel, aucun crédit utilisé
python -m membraneai.cli review --pred runs/unet/pred

# Appels réels, d'abord sur une image
export MEMBRANEAI_ANTHROPIC_KEY=...   # clé fournie par le hackathon
python -m membraneai.cli review --pred runs/unet/pred --run --limit 1 --no-report
python -m membraneai.cli review --pred runs/unet/pred --run
```

**Crédits :** le pipeline utilise uniquement la clé API fournie par le hackathon, lue dans `MEMBRANEAI_ANTHROPIC_KEY`. Il ne lit jamais `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` ni un profil `ant auth login`, et refuse de tourner si la variable est vide. N'y mettez pas une clé personnelle : les crédits personnels de l'équipe ne doivent pas servir au hackathon. Ne mettez jamais la clé dans le code ni dans le dépôt.

Modèle : `claude-opus-5-5`, avec repli automatique côté serveur si une requête est refusée. Une revue coûte un appel par image, le rapport un appel.
