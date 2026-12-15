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
