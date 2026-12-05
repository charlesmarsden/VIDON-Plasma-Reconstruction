#!/bin/bash
# Three analyses of every finished run on the validation shots: error against the distance to the nearest
# site, the parts of the current error, and the number of sites at which LSE has the same error.
# Writes four tables into results/tables.
#
# Submit from the repository root:   sbatch slurm/analyze_runs.slurm
#
# Nothing is trained. Every finished run is computed again each time, so the job can be submitted again.
#SBATCH --job-name=analyze-runs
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
"$PYTHON" -m flare_reconstruction analyze
