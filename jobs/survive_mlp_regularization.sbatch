#!/bin/bash
#SBATCH --job-name=mlp-regularization
#SBATCH --account=miao83
#SBATCH --partition=cpu
#SBATCH --qos=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --time=00:15:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mlp-sweep-mpl-$SLURM_JOB_ID"
.venv/bin/python -m unittest discover -s tests
.venv/bin/python models/survive_mlp_regularization.py --jobs "$SLURM_CPUS_PER_TASK"
