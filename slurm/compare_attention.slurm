#!/bin/bash
# The VIDON with the attention decoder at 64 latent tokens, alone and added to LSE, value loss only.
# Compare with the learned trunk at rank 64 from compare_networks.slurm, which uses the same settings.
#
# Submit from the repository root:   sbatch slurm/compare_attention.slurm
#
# The network added to LSE starts from the weights of the other, so it trains after it. A training run
# that has finished is skipped, so the job can be submitted again if it fails or runs out of time. A run
# that was cut off starts again from the beginning.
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

bash slurm/run_together.sh "train --trunk attention --rank 64" &&
  exec bash slurm/run_together.sh "train --trunk attention --rank 64 --lse"
