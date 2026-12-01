#!/bin/bash
#SBATCH --job-name=yy-wren-report
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=report-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./environment.sh
srun -n1 -c1 "$WREN_PYTHON" report.py
