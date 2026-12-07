#!/bin/bash
# The four networks at one rank, value loss only, scored on the validation shots.
#
# Submit from the repository root:   sbatch slurm/compare_networks.slurm 64 1 2      (the rank, then optionally the seeds)
#
# Up to four runs train at the same time on one GPU. A network added to LSE starts from the weights of
# the same network without LSE, so those two train after the other two. One job per rank keeps each job
# short, and a short job starts sooner. A training run that has finished is skipped, so the job can be
# submitted again if it fails or runs out of time. The baselines are scored by:
# python -m flare_reconstruction baselines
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
SEEDS=${@:2}
alone=() added=()
for seed in ${SEEDS:-0}; do
  for trunk in learned svd; do
    alone+=("train --trunk $trunk --rank $RANK --seed $seed")
    added+=("train --trunk $trunk --rank $RANK --seed $seed --lse")
  done
done
bash slurm/run_together.sh "${alone[@]}"
status=$?
bash slurm/run_together.sh "${added[@]}" || status=1
exit $status
