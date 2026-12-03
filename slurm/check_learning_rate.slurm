#!/bin/bash
# Three of the networks again at a learning rate of 1e-3 instead of 3e-3, to see whether the rate holds
# them back. Each run also reports its error on training shots, which shows whether it overfits.
#
# Submit from the repository root:   sbatch slurm/check_learning_rate.slurm
#
# The runs are named ..._lr0.001, so the results at 3e-3 are kept. A run that has finished is skipped,
# so the job can be submitted again if it fails or runs out of time.
#SBATCH --job-name=check-learning-rate
#SBATCH --output=runs/logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=04:00:00
#SBATCH -A pppl

set -uo pipefail

PYTHON=/scratch/gpfs/cm0902/flare/env/bin/python
COMMANDS=(
  "train --trunk learned --rank 32 --learning-rate 1e-3"
  "train --trunk learned --rank 64 --learning-rate 1e-3"
  "train --trunk svd --rank 64 --lse --learning-rate 1e-3"
)

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'no GPU is visible'; print(torch.__version__, torch.cuda.get_device_name(0))" || exit 1

status=0
for command in "${COMMANDS[@]}"; do
  echo "=== $command"
  "$PYTHON" -m flare_reconstruction $command || status=1  # a failed run does not stop the ones after it
done
exit $status
