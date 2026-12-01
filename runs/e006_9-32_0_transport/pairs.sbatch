#!/bin/bash
#SBATCH --job-name=yy-cube-pod2
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --hint=nomultithread
#SBATCH --gres=gpu:5090:8
#SBATCH --mem=256G
#SBATCH --time=3-00:00:00
#SBATCH --output=pairs-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./environment.sh
srun -n1 -c32 "$CUBE_PYTHON" "$CUBE_BIND" "$CUBE_PYTHON" -m cube.workflow pairs.input --resume
