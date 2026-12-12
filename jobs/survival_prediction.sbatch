#!/bin/bash
#SBATCH --job-name=metabric-survival
#SBATCH --account=miao83
#SBATCH --partition=cpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:25:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/metabric-mpl-$SLURM_JOB_ID"
.venv/bin/python models/survive_prediction.py "$@"
