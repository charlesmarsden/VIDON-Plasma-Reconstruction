#!/bin/bash
# The learned-trunk VIDON with one loss term added to the value loss, at weights 0.1, 0.3, 3 and 10.
# With the runs at weight 1 of compare_losses.slurm, these show how sensitive each term is to its weight.
#
# Submit from the repository root:   sbatch slurm/sweep_loss_weights.slurm 64      (the rank)
#
# Four runs train at a time on one GPU. A training run that has finished is skipped, so the job can be
# submitted again if it fails or runs out of time.
#SBATCH --job-name=sweep-loss-weights
#SBATCH --output=runs/logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH -A pppl

RANK=${1:-64}
COMMANDS=()
for weight in 0.3 3 0.1 10; do
  for term in gradient current divergence; do
    COMMANDS+=("train --trunk learned --rank $RANK --$term-weight $weight")
  done
done
exec bash slurm/run_together.sh "${COMMANDS[@]}"
