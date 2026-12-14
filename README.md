# Image generation with a diffusion model

## Goal

Build a diffusion model from scratch in PyTorch, train it, and use it to generate new images from pure noise. We generate clothes (FashionMNIST, 32x32) and faces (CelebA, 64x64).

## Paper

Tero Karras, Miika Aittala, Timo Aila, Samuli Laine, *Elucidating the Design Space of Diffusion-Based Generative Models*, NeurIPS 2022. [PDF](https://openreview.net/pdf?id=k7FuTOWMOc7)

## Trained models

| Model | Dataset | Epochs |
|---|---|---|
| **Baseline**: plain convolutional network, not told the noise level | FashionMNIST | 10 |
| **Conditioned**: same network, but it knows the noise level | FashionMNIST | 10 and 50 |
| **U-Net**: also conditioned, works at several image sizes | FashionMNIST | 50 |
| **U-Net** | CelebA | 50 |

## Evaluation

- **Loss** on images that were not used for training.
- **FID**: compares 10,000 generated images with 10,000 real test images. Lower is better.

The results are in `small_report.ipynb`.

## Files

| File | Role |
|---|---|
| `small_report.ipynb` | Report with the results and the generated images |
| `notebook.ipynb` | Small tests made during the project |
| `data.py` | Loads the datasets |
| `helpers.py` | Noise levels, coefficients of the paper and denoising function |
| `model.py` | Baseline network |
| `diffusion_model.py` | Conditioned network |
| `UNetmodel.py` | U-Net |
| `train.py` | Trains a model |
| `sample.py` | Generates images |
| `fid.py` | Computes the FID |
| `job_script.sh` | Runs a script on the cluster |
| `checkpoints/` | Weights of the trained models |
| `samples/`, `samples_celeba/` | Generated images |
| `slurm_logs/` | Logs of the runs on the cluster |
| `project_instructions/` | Instructions of the project |
| `requirements.txt`, `environment.yml` | Python packages |
