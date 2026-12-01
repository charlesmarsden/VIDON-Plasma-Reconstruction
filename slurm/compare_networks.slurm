#!/bin/bash
# Baselines and the four networks at three ranks, value loss only, scored on the validation shots.
#
# Submit from the repository root:   sbatch slurm/compare_networks.slurm
#
# Everything runs in one job, one after another, because each job waits in the GPU queue separately.
# A training run that has finished is skipped, so the job can be submitted again if it fails or runs
# out of time. Rank 64 comes first because it is the most informative.
#SBATCH --job-name=compare-networks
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
  "baselines"
  "train --trunk learned --rank 64"
  "train --trunk svd --rank 64"
  "train --trunk learned --rank 64 --lse"
  "train --trunk svd --rank 64 --lse"
  "train --trunk learned --rank 128"
  "train --trunk svd --rank 128"
  "train --trunk learned --rank 128 --lse"
  "train --trunk svd --rank 128 --lse"
  "train --trunk learned --rank 32"
  "train --trunk svd --rank 32"
  "train --trunk learned --rank 32 --lse"
  "train --trunk svd --rank 32 --lse"
)

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'no GPU is visible'; print(torch.__version__, torch.cuda.get_device_name(0))" || exit 1

status=0
for command in "${COMMANDS[@]}"; do
  echo "=== $command"
  "$PYTHON" -m flare_reconstruction $command || status=1  # a failed run does not stop the ones after it
done
exit $status
