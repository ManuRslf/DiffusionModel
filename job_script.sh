#!/bin/bash
# Usage: mkdir -p slurm_logs && sbatch job_script.sh [script.py]   (default: train.py)
#SBATCH --partition=shared-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%j.out

source ~/miniconda3/etc/profile.d/conda.sh
conda activate deepl
python -u "${1:-train.py}"
