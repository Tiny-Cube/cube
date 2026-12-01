#!/bin/bash
#SBATCH --job-name=yy-wren-mobility
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:5090:1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=kmc-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./environment.sh
"$WREN_PYTHON" index_reorganization.py "$HOME/codex/e006-electron-restart-I5zFCIy9/monomers"
srun -n1 -c4 "$WREN_PYTHON" "$WREN_BIND" "$WREN_PYTHON" -m wren.workflow kmc.input --resume
