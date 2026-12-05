#!/bin/bash
# The VIDON with the attention decoder at 64 latent tokens, alone and added to LSE, value loss only.
# Compare with the learned trunk at rank 64 from compare_networks.slurm, which uses the same settings.
#
# Submit from the repository root:   sbatch slurm/compare_attention.slurm
#
# A training run that has finished is skipped, so the job can be submitted again if it fails or runs
# out of time. A run that was cut off starts again from the beginning.
#SBATCH --job-name=compare-attention
#SBATCH --output=runs/logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=24:00:00
#SBATCH -A pppl

set -uo pipefail

PYTHON=/scratch/gpfs/cm0902/flare/env/bin/python
COMMANDS=(
  "train --trunk attention --rank 64"
  "train --trunk attention --rank 64 --lse"
)

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'no GPU is visible'; print(torch.__version__, torch.cuda.get_device_name(0))" || exit 1

status=0
for command in "${COMMANDS[@]}"; do
  echo "=== $command"
  "$PYTHON" -m flare_reconstruction $command || status=1  # a failed run does not stop the one after it
done
exit $status
