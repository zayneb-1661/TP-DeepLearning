#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:20:00
#SBATCH -J tp7-ex1
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp7_env.sh
echo "SLURM_JOB_ID=${SLURM_JOB_ID} HOST=$(hostname)"
nvidia-smi -L
python - <<'PY'
import torch
p=torch.cuda.get_device_properties(0)
print(f"GPU: {p.name}; memoire: {p.total_memory / 2**30:.2f} GiB")
PY
# SimCLR, 30 époques (≈ 11 min mesurées sur MIG), N = 512 comme les checkpoints de l'enseignant.
# --max-minutes arrête proprement avant la limite SLURM.
python -u train_simclr.py --tag e30 --epochs 30 --batch-size 512 --tau 0.2 --max-minutes 17
