#!/bin/bash
#SBATCH --job-name=build_dsp_helpers
#SBATCH --output=/home/habjan.e/TNG/Sandbox_notebooks/DS+_slurm_logs/build_dsp_helpers_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --partition=short

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate cl_dyn

set -e

CODE_DIR=/home/habjan.e/TNG/TNG_cluster_dynamics/DS+/dsp_sidm_helpers
srun --cpu-bind=cores python3 $CODE_DIR/build_group_table.py
srun --cpu-bind=cores python3 $CODE_DIR/build_stellar_gap.py
