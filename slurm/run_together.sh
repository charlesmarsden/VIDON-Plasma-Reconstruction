# Runs the commands of the package given as arguments, up to four at a time, on the one GPU of a job.
# Several training runs share the GPU so that a job is shorter than with one run after another, and a
# shorter job starts sooner. Every output line is marked with its command. The exit status is 0 only if
# every command succeeded.
#
# Used by the job scripts in this folder:   bash slurm/run_together.sh "train --rank 64" "train --rank 32"

PYTHON=${PYTHON:-/scratch/gpfs/cm0902/flare/env/bin/python}  # set PYTHON=echo to list the commands of a job
export PYTHON
export OMP_NUM_THREADS=2

run() {
  "$PYTHON" -m flare_reconstruction $1 2>&1 | sed -u "s|^|[$1] |"
}
export -f run

"$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'no GPU is visible'; print(torch.__version__, torch.cuda.get_device_name(0))" || exit 1
printf '%s\n' "$@" | xargs -P 4 -I{} bash -c 'set -o pipefail; run "{}"'
