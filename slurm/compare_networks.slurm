#!/bin/bash
# Baselines and the four networks at three ranks, value loss only, scored on the validation shots.
#
# Submit from the repository root:
#   sbatch slurm/compare_networks.slurm                 every task, two at a time
#   sbatch --array=0-1 slurm/compare_networks.slurm     the baselines and the first network only
#
# A training run that has finished is skipped, so the array can be submitted again after a failure.
#SBATCH --job-name=compare-networks
#SBATCH --output=runs/logs/%x-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH -A pppl
#SBATCH --array=0-12%2

set -euo pipefail

PYTHON=/scratch/gpfs/cm0902/flare/env/bin/python
COMMANDS=(
  "baselines"
  "train --trunk learned --rank 32"
  "train --trunk learned --rank 64"
  "train --trunk learned --rank 128"
  "train --trunk learned --rank 32 --lse"
  "train --trunk learned --rank 64 --lse"
  "train --trunk learned --rank 128 --lse"
  "train --trunk svd --rank 32"
  "train --trunk svd --rank 64"
  "train --trunk svd --rank 128"
  "train --trunk svd --rank 32 --lse"
  "train --trunk svd --rank 64 --lse"
  "train --trunk svd --rank 128 --lse"
)

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'no GPU is visible'; print(torch.__version__, torch.cuda.get_device_name(0))"
"$PYTHON" -m flare_reconstruction ${COMMANDS[$SLURM_ARRAY_TASK_ID]}
