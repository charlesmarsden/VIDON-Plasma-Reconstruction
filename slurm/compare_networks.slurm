#!/bin/bash
# The four networks at one rank and seed, value loss only, scored on the validation shots.
#
# Submit from the repository root:   sbatch slurm/compare_networks.slurm 64      (the rank, then optionally the seed)
#
# Three runs train at the same time on one GPU. The learned network added to LSE starts from the weights
# of the learned network, so it trains after them. One job per rank keeps each job short, and a short
# job starts sooner. A training run that has finished is skipped, so the job can be submitted again if
# it fails or runs out of time. The baselines are scored by: python -m flare_reconstruction baselines
#SBATCH --job-name=compare-networks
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
bash slurm/run_together.sh \
  "train --trunk learned --rank $RANK --seed $SEED" \
  "train --trunk svd --rank $RANK --seed $SEED" \
  "train --trunk svd --rank $RANK --seed $SEED --lse"
status=$?
bash slurm/run_together.sh "train --trunk learned --rank $RANK --seed $SEED --lse" || status=1
exit $status
