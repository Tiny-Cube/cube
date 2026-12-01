#!/bin/bash
#SBATCH --job-name=yy-cube-mobility
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --gres=gpu:5090:1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=kmc-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./environment.sh
"$CUBE_PYTHON" index_reorganization.py "$HOME/codex/e006-electron-restart-I5zFCIy9/monomers"
srun -n1 -c4 "$CUBE_PYTHON" "$CUBE_BIND" "$CUBE_PYTHON" -m cube.workflow kmc.input --resume
