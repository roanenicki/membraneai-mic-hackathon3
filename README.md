# MembraneAI – ML for Microscopy Hackathon 3

**Challenge 1.11 – AI-Powered Basement Membrane Segmentation and Quantification**
(Charité – Universitätsmedizin Berlin / Humboldt University of Berlin)

Automated segmentation of basement membranes (basal lamina) in electron micrographs of human lung tissue (TEM + SBF-SEM), and quantification of their thickness, continuity, interruptions and irregularities.

## Team

| Member | Role |
|---|---|
| Bleriot (team lead) | Data pipeline, segmentation model, quantification, Streamlit demo |
| Giuseppe Di Palma | Electron microscopy lead: interpretation, annotation review, metric definition |
| Irene González López | Data & biology: dataset exploration, annotation, biological context |

## Data

Official dataset (NOMAD, CC BY 4.0): https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ

| | TEM | SBF-SEM |
|---|---|---|
| Image size | 2048 × 2105 px | 4638 × 4068 px |
| Pixel size | 15.61 nm | 7 nm |
| Type | 8-bit greyscale | 8-bit greyscale |

Data is **not** stored in this repo. Download the TIF folders from NOMAD into `MyDrive/MembraneAI/data/` (Google Drive) to use the Colab notebooks.

## Quick start (Colab)

Open `notebooks/01_starter_baseline.ipynb` in Colab:
`https://colab.research.google.com/github/roanenicki/membraneai-mic-hackathon3/blob/main/notebooks/01_starter_baseline.ipynb`

Use **File → Save a copy in Drive** to keep your own edits.

## Plan

| When (UTC+1) | Goal |
|---|---|
| Dec 14 (evening) | Read the challenge, explore the data, repo + Colab ready |
| Dec 15 | Kick-off 15:00 · first 20–30 annotated crops · data loader + baseline segmentation |
| Dec 16 | U-Net training · thickness/continuity metrics · validation by Giuseppe |
| Dec 17 (morning) | Streamlit demo · slides · final submission |

## Repo structure

```
notebooks/   Colab notebooks (exploration, baseline, training)
src/         Reusable code (data loading, metrics, models)
app/         Streamlit demo
results/     Metrics CSV and figures (small files only)
```
