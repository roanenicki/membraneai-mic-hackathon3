# MembraneAI – ML for Microscopy Hackathon 3

**Challenge 1.11 – AI-Powered Basement Membrane Segmentation and Quantification**
(Charité – Universitätsmedizin Berlin / Humboldt University of Berlin)

We segment the basement membrane (basal lamina) of the human lung on transmission electron microscopy (TEM) images with a pretrained U-Net and a topology-aware loss (clDice), turn the mask into physical measurements (length, continuity, interruptions, relative thickness), and have Claude review every segmentation before the numbers are reported.

![MembraneAI](assets/thumbnail.jpg)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/roanenicki/membraneai-mic-hackathon3/blob/main/notebooks/02_unet_cldice_colab.ipynb)

## Results (final run)

Validation on 2 whole images held out from training (Os80_IIb_17 and Os80_IIb_38), best checkpoint with flip TTA:

| Method | Dice | IoU | clDice |
|---|---|---|---|
| Sato ridge filter (untuned) | 0.014 | 0.007 | 0.015 |
| **U-Net + clDice (ours)** | **0.566** | **0.397** | **0.699** |

- **Review by Claude (46 TEM images):** measurements rated partial for 12 images (kept) and not reliable for 34 (left out); 8 segmentations rated poor.
- **On the 12 retained images** (each file's own pixel size): 350 µm of membrane traced, continuity index 0.41 ± 0.19, 1.96 ± 1.17 interruptions per 10 µm, mask width 97 ± 36 nm.
- **Limits:** the mask width is not a validated thickness, because the annotations are fixed-width strokes (the network learns the stroke width, not the lamina densa). The TEM pixel size varies between files (2.55–25.73 nm); measurements use each file's own value (fix spotted by Md), but the model was trained assuming 15.61 nm/pixel. Validation rests on 2 images, split by file: about two-thirds of validation image 17 shows the same tissue as training image 11 at another magnification (found by Giuseppe Di Palma), so image 17 likely flatters the scores; image 38 has no such overlap (Dice 0.513, clDice 0.668). The review also doubts that the structure annotated on image 17 is a basement membrane.

## Method

1. **Masks** read from the organizers' coloured annotations (`*_Basallamina.tif`, 9 images).
2. **Rescale** every image to 14 nm per pixel. The pixel size is read from each file's metadata (TEM 2.55–25.73 nm/px, SBF-SEM 7 nm/px).
3. **U-Net** with an EfficientNet-B3 encoder pretrained on ImageNet, 512 px tiles sampled around the membrane.
4. **Loss:** Dice + BCE + soft-clDice (Shit et al., CVPR 2021) after 3 warm-up epochs, so breaks in the membrane are penalised.
5. **Inference:** sliding window with smooth blending and flip TTA.
6. **Quantification** along the mask skeleton: relative thickness (mean, median, p10, p90, CV), total length, number of segments, continuity index (longest segment ÷ total length), interruptions (segment ends less than 1.5 µm apart) per 10 µm.
7. **Review by Claude** (`claude-opus-5-5`): each raw image is shown beside its predicted mask; Claude flags false positives (collagen, cell membranes), missed segments and artificial gaps, and rates whether the image's measurements can be trusted. A report is drafted from the numbers only.

Details: [PIPELINE.md](PIPELINE.md). Two-page summary: [docs/MembraneAI_summary.pdf](docs/MembraneAI_summary.pdf). Video: https://www.youtube.com/watch?v=YJgDIrPooDE

## Quick start

1. Download the TIF folders from the [NOMAD dataset](https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ) (CC BY 4.0) into `MyDrive/MembraneAI/data/` on Google Drive.
2. Open `notebooks/02_unet_cldice_colab.ipynb` in Colab (badge above) with a T4 GPU and run the cells in order. Training takes about 25 minutes.
3. For the Claude review, add the hackathon API key to the Colab secrets as `MEMBRANEAI_ANTHROPIC_KEY`. Without it the review runs as a dry run and spends nothing.

Command line:

```bash
pip install -r requirements.txt
python -m membraneai.cli check   --data DATA --out runs/check
python -m membraneai.cli train   --data DATA --out runs/unet --epochs 40 --val-names Os80_IIb_17,Os80_IIb_38
python -m membraneai.cli predict --data DATA --ckpt runs/unet/best.pt --out runs/unet/pred
python -m membraneai.cli review  --pred runs/unet/pred            # dry run
python -m membraneai.cli review  --pred runs/unet/pred --run      # real calls
```

No data? `python tests/make_synthetic.py /tmp/synth`, then the same commands with `--data /tmp/synth --weights none`.

## Repository

```
membraneai/   data loading, model, losses, metrics, quantification, Claude review, CLI
notebooks/    01 starter baseline (ridge filter) · 02 U-Net + clDice pipeline (final) · 03 Md's calibrated TEM and SBF-SEM quantification
tests/        synthetic data generator
```

## Team

| Member | Role |
|---|---|
| Bleriot Hyonta | Team lead |
| Giuseppe Di Palma | Pipeline, electron microscopy interpretation |
| Md Sakib Hasan Khan | Measurements |
| Vincess Dongmo | ML and pipeline |

## License

MIT. The dataset is CC BY 4.0 (NOMAD).
