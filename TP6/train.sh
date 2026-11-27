#!/bin/bash
#SBATCH --account=csc_8607
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:20:00
#SBATCH -J tp6-train
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source tp6_env.sh
python -u gpu_info.py
# A adapter apres l'exercice 3 selon la configuration mesurée la plus rapide.
python -u train.py --tag best --precision bf16 --channels-last --compile --epochs 2
