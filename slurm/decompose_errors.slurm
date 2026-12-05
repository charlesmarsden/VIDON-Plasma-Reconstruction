#!/bin/bash
# Trunk and branch errors of every finished network, on the training and validation shots.
# Writes decomposition.csv, and modes.csv for an SVD trunk, into the folder of each run.
#
# Submit from the repository root:   sbatch slurm/decompose_errors.slurm
#
# Nothing is trained. Every finished run is computed again each time, so the job can be submitted again.
#SBATCH --job-name=decompose-errors
#SBATCH --output=runs/logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=01:00:00
#SBATCH -A pppl

set -uo pipefail

PYTHON=/scratch/gpfs/cm0902/flare/env/bin/python

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$PYTHON" -m flare_reconstruction decompose
