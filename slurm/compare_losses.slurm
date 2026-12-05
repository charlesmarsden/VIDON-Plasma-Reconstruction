#!/bin/bash
# The learned-trunk VIDON under the seven loss conditions that add terms to the value loss, at weight 1.
# S is the gradient term, D the divergence term and A the current (Ampere) term. The eighth condition,
# the value loss alone, is the learned network of compare_networks.slurm at the same rank and seed.
#
# Submit from the repository root:   sbatch slurm/compare_losses.slurm 64      (the rank, then optionally the seed)
#
# Four runs train at a time on one GPU, in the order below. A training run that has finished is skipped,
# so the job can be submitted again if it fails or runs out of time.
#SBATCH --job-name=compare-losses
#SBATCH --output=runs/logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=04:00:00
#SBATCH -A pppl

RANK=${1:-64}
SEED=${2:-0}
TRAIN="train --trunk learned --rank $RANK --seed $SEED"
exec bash slurm/run_together.sh \
  "$TRAIN --gradient-weight 1" \
  "$TRAIN --current-weight 1" \
  "$TRAIN --gradient-weight 1 --current-weight 1" \
  "$TRAIN --divergence-weight 1" \
  "$TRAIN --divergence-weight 1 --current-weight 1" \
  "$TRAIN --gradient-weight 1 --divergence-weight 1" \
  "$TRAIN --gradient-weight 1 --divergence-weight 1 --current-weight 1"
