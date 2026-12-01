# Site-specific gpu-sui runtime, sourced from the submitted run directory.
runtime="$HOME/codex/e006-electron-restart-I5zFCIy9"
export CUBE_PYTHON="$runtime/python/bin/python3.11" CUBE_BIND="$runtime/bind.py"
export PYTHONPATH="$PWD/src:$PWD/plotting" PYTHONNOUSERSITE=1
export CUDA_PATH=/usr/local/cuda-12.8
export LD_LIBRARY_PATH="$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}"
export TMPDIR="$PWD/cache/tmp-$SLURM_JOB_ID" CUPY_CACHE_DIR="$PWD/cache/cupy" CUDA_CACHE_PATH="$PWD/cache/cuda" MPLCONFIGDIR="$PWD/cache/mpl"
mkdir -p "$TMPDIR" "$CUPY_CACHE_DIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
