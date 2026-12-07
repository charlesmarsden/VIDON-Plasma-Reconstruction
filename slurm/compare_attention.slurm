#!/bin/bash
# The VIDON with the attention decoder at 64 latent tokens, alone and added to LSE, value loss only.
# Compare with the learned trunk at rank 64 from compare_networks.slurm, which uses the same settings.
#
# Submit from the repository root:   sbatch slurm/compare_attention.slurm 1 2      (optionally the seeds)
#
# The network added to LSE starts from the weights of the other, so it trains after it. The seeds train
# at the same time. A training run that has finished is skipped, so the job can be submitted again if it
# fails or runs out of time. A run that was cut off starts again from the beginning.
#SBATCH --job-name=compare-attention
#SBATCH --output=runs/logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=10:00:00
#SBATCH -A pppl

alone=() added=()
for seed in ${@:-0}; do
  alone+=("train --trunk attention --rank 64 --seed $seed")
  added+=("train --trunk attention --rank 64 --seed $seed --lse")
done
bash slurm/run_together.sh "${alone[@]}"
status=$?
bash slurm/run_together.sh "${added[@]}" || status=1
exit $status
