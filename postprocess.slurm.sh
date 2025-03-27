#!/bin/bash
#SBATCH --job-name=postprocess
#SBATCH --array=0-9
#SBATCH --ntasks=1
#SBATCH --time=2-00:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=32
#SBATCH --output=nwr_%A_%a.out
#SBATCH --error=nwr_%A_%a.err

# Log path prefix
LOG_PATH_PREFIX="/home/peli/mem_profiler/logs"

# List of input files
INPUT_FILES=(
    "polybench-3DConvolution/polybench-3DConvolution_2025-03-20_02-41-17.sim.csv"
    "bert-base-uncased/bert-base-uncased_2025-03-27_07-47-47.sim.csv"
    "llama-3.2-11b-vision/llama-3.2-11b-vision_2025-03-20_03-12-25.sim.csv"
    "polybench-adi/polybench-adi_2025-03-18_02-02-44.sim.csv"
    "polybench-fdtd2d/polybench-fdtd2d_2025-03-18_02-39-12.sim.csv"
    "polybench-gramschmidt/polybench-gramschmidt_2025-03-20_06-02-58.sim.csv"
    "polybench-jacobi1D/polybench-jacobi1D_2025-03-20_02-39-42.sim.csv"
    "polybench-jacobi2D/polybench-jacobi2D_2025-03-20_02-54-19.sim.csv"
    "polybench-lu/polybench-lu_2025-03-20_02-45-42.sim.csv"
    "logs/stable-diffusion/stable-diffusion_2025-03-19_13-11-49.sim.csv"
)

WORKLOAD_NAMES=(
    "polybench-3DConvolution"
    "bert-base-uncased"
    "llama-3.2-11b-vision"
    "polybench-adi"
    "polybench-fdtd2d"
    "polybench-gramschmidt"
    "polybench-jacobi1D"
    "polybench-jacobi2D"
    "polybench-lu"
    "stable-diffusion"
)

INPUT_FILE=${INPUT_FILES[$SLURM_ARRAY_TASK_ID]}
WORKLOAD_NAME=${WORKLOAD_NAMES[$SLURM_ARRAY_TASK_ID]}

# Initialize Conda
CONDA_BASE=$(conda info --base)
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate lt-prof
# source /home/peli/mem_profiler/setup.sh && python3 /home/peli/mem_profiler/backend/python-scripts/accel_sim.py --sample --post-process ${LOG_PATH_PREFIX}/${INPUT_FILE} ${WORKLOAD_NAME}

source /home/peli/mem_profiler/setup.sh && python3 -u /home/peli/mem_profiler/frontend/gain_cell_frontend.py --sample ${LOG_PATH_PREFIX}/${INPUT_FILE} 
