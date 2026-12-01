#!/bin/bash
#SBATCH --job-name=yy-cube-fill
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=filling-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./environment.sh
srun -n1 -c1 "$CUBE_PYTHON" -m cube.workflow filling.input --resume
