#!/bin/bash
#SBATCH --job-name=precompute_gal_list
#SBATCH --output=/home/habjan.e/TNG/Sandbox_notebooks/DS+_slurm_logs/precompute_gal_list_%A_%a.log
#SBATCH --array=0-7
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --partition=short

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate cl_dyn

# One array task per simulation; each processes that simulation's 100 clusters.
SIMS=(TNG300-1 TNG300-2 TNG300-3 CDMb SIDM0.1b SIDM0.3b SIDM1b vdSIDMb)
sim=${SIMS[$SLURM_ARRAY_TASK_ID]}

srun --cpu-bind=cores python3 /home/habjan.e/TNG/TNG_cluster_dynamics/DS+/dsp_analysis_code/precompute_gal_list.py "$sim"
