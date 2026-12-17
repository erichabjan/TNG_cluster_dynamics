#!/bin/bash
#SBATCH --job-name=dsp_sidm_analysis
#SBATCH --output=/home/habjan.e/TNG/Sandbox_notebooks/DS+_slurm_logs/dsp_sidm_analysis_%A_%a.log
#SBATCH --array=0-799%50
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --time=12:00:00
#SBATCH --mem=4G
#SBATCH --partition=short

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate cl_dyn

# TNG300 halo ids are 0-99,BAHAMAS GrNm ids 1-100.
SIMS=(TNG300-1 TNG300-2 TNG300-3 CDMb SIDM0.1b SIDM0.3b SIDM1b vdSIDMb)
sim=${SIMS[$((SLURM_ARRAY_TASK_ID % 8))]}
rank=$((SLURM_ARRAY_TASK_ID / 8))
if [[ $sim == TNG300-* ]]; then
    cluster_id=$rank
else
    cluster_id=$((rank + 1))
fi

srun --cpu-bind=cores python3 /home/habjan.e/TNG/TNG_cluster_dynamics/DS+/dsp_analysis_code/analysis_script.py "$sim" "$cluster_id"
