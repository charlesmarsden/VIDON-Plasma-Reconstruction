#!/bin/bash
# The VIDON with the attention decoder, alone and added to LSE, with the gradient term or the current term
# added to the value loss at weight 0.1. These two terms lowered an error of the learned network, and 0.1
# is the weight at which each cost it the least field error. They are tried here on the network that scores
# best. Compare with the value-loss runs of compare_attention.slurm at the same seeds.
#
# Submit from the repository root:   sbatch slurm/attention_losses.slurm 1 2      (optionally the seeds)
#
# A network added to LSE starts from the weights of the same network without LSE, so it trains after it.
# A training run that has finished is skipped, so the job can be submitted again if it fails or runs out
# of time. A run that was cut off starts again from the beginning.
#SBATCH --job-name=attention-losses
#SBATCH --output=runs/logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=08:00:00
#SBATCH -A pppl

alone=() added=()
for seed in ${@:-0}; do
  for term in gradient current; do
    alone+=("train --trunk attention --rank 64 --seed $seed --$term-weight 0.1")
    added+=("train --trunk attention --rank 64 --seed $seed --$term-weight 0.1 --lse")
  done
done
bash slurm/run_together.sh "${alone[@]}"
status=$?
bash slurm/run_together.sh "${added[@]}" || status=1
exit $status
