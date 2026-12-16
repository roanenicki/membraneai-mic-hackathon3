# MembraneAI – challenge 1.11: U-Net + clDice pipeline

Code in `membraneai/`, Colab notebook `notebooks/02_unet_cldice_colab.ipynb`.

## What the code does
- **Data** (`membraneai/data.py`): reads the NOMAD TIFs, the organizers' masks (`*_Basallamina.tif`, coloured stroke or difference with the raw image, misspelt names included), the team's masks (PNG) and crop pairs. Brings TEM (15.61 nm/px) and SBF-SEM (7 nm/px) to the same scale (14 nm/px by default).
- **Model** (`engine.py`): `segmentation_models_pytorch` U-Net, ImageNet EfficientNet-B3 encoder, 1 input channel, 512 px tiles mostly centred on the membrane, augmentations.
- **Loss** (`losses.py`): (Dice + BCE), then + soft-clDice (Shit et al. 2021) after 3 epochs.
- **Evaluation** (`metrics.py`): Dice, IoU and clDice per validation image, compared with the ridge filter of notebook 01.
- **Quantification**: thickness (mean, median, p10, p90, CV), length, continuity, number and size of interruptions, in nm and µm.
- **Inference**: overlapping sliding window, flip TTA, PNG masks + overlays + `quantification.csv`.

## Commands
```
python -m membraneai.cli check   --data DATA --out runs/check            # then look at runs/check/mask_preview.png
python -m membraneai.cli train   --data DATA --out runs/unet1 --epochs 40
python -m membraneai.cli predict --data DATA --ckpt runs/unet1/best.pt --out runs/unet1/pred
```
Test without data: `python tests/make_synthetic.py /tmp/synth`, then the same commands with `--data /tmp/synth --weights none`.

## Review and report by Claude

After `predict`, the `review` command adds a Claude layer:

- **Review:** Claude looks at each overlay (raw image on the left, predicted mask on the right) with its measurements, and flags collagen taken for the basal lamina, missed segments and artificial gaps. Output: `claude_review.csv` (verdict, confidence, how far the quantification can be trusted).
- **Report:** from `quantification.csv`, the review and the validation scores, Claude writes a cautious biological interpretation for the 1-2 page summary. Output: `claude_report.md`. It uses only the numbers provided.

```bash
# Dry run (default): prepares the requests, no call, no credit used
python -m membraneai.cli review --pred runs/unet/pred

# Real calls, first on one image
export MEMBRANEAI_ANTHROPIC_KEY=...   # key provided by the hackathon
python -m membraneai.cli review --pred runs/unet/pred --run --limit 1 --no-report
python -m membraneai.cli review --pred runs/unet/pred --run
```

**Credits:** the pipeline only uses the API key provided by the hackathon, read from `MEMBRANEAI_ANTHROPIC_KEY`. It never reads `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` or an `ant auth login` profile, and refuses to run if the variable is empty. Do not put a personal key in it, and never put the key in the code or the repository.

Model: `claude-opus-5-5`, with automatic server-side fallback if a request is declined. The review costs one call per image, the report one call.
