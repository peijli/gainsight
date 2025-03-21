#!/bin/bash
#SBATCH --job-name=no_write_allocate
#SBATCH --array=0-7
#SBATCH --ntasks=1
#SBATCH --time=1-00:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=6
#SBATCH --output=nwr_%A_%a.out
#SBATCH --error=nwr_%A_%a.err

# Log path prefix
LOG_PATH_PREFIX="/home/peli/mem_profiler/logs"

# List of input files
INPUT_FILES=(
    "bert-base-uncased/bert-base-uncased_2025-03-19_04-14-04.sim.csv"
    # "llama-3.2-1b/llama-3.2-1b_2025-03-19_04-14-04.sim.csv"
    "llama-3.2-11b-vision/llama-3.2-11b-vision_2025-03-19_04-14-04.sim.csv"
    "polybench-2DConvolution/polybench-2DConvolution_2025-03-18_02-02-44.sim.csv"
    "polybench-3DConvolution/polybench-3DConvolution_2025-03-18_02-02-44.sim.csv"
    # "polybench-3mm/polybench-3mm_2025-03-18_02-02-44.sim.csv"
    # "polybench-adi/polybench-adi_2025-03-18_02-02-44.sim.csv"
    # "polybench-atax/polybench-atax_2025-03-18_02-02-44.sim.csv"
    # "polybench-bicg/polybench-bicg_2025-03-18_02-02-44.sim.csv"
    # "polybench-fdtd2d/polybench-fdtd2d_2025-03-18_02-39-12.sim.csv"
    # "polybench-gemm/polybench-gemm_2025-03-18_02-57-44.sim.csv"
    # "polybench-gemver/polybench-gemver_2025-03-18_03-00-08.sim.csv"
    # "polybench-gesummv/polybench-gesummv_2025-03-18_03-44-15.sim.csv"
    "polybench-gramschmidt/polybench-gramschmidt_2025-03-18_04-14-34.sim.csv"
    "polybench-jacobi1D/polybench-jacobi1D_2025-03-18_04-16-30.sim.csv"
    "polybench-jacobi2D/polybench-jacobi2D_2025-03-18_04-35-54.sim.csv"
    "polybench-lu/polybench-lu_2025-03-18_04-49-18.sim.csv"
    # "polybench-mvt/polybench-mvt_2025-03-18_04-57-45.sim.csv"
)

WORKLOAD_NAMES=(
    "bert-base-uncased.py"
    # "llama-3.2-1b.py"
    "llama-3.2-11b-vision.py"
    "polybench-2DConvolution"
    "polybench-3DConvolution"
    # "polybench-3mm"
    # "polybench-adi"
    # "polybench-atax"
    # "polybench-bicg"
    # "polybench-fdtd2d"
    # "polybench-gemm"
    # "polybench-gemver"
    # "polybench-gesummv"
    "polybench-gramschmidt"
    "polybench-jacobi1D"
    "polybench-jacobi2D"
    "polybench-lu"
    # "polybench-mvt"
)

INPUT_FILE=${INPUT_FILES[$SLURM_ARRAY_TASK_ID]}
WORKLOAD_NAME=${WORKLOAD_NAMES[$SLURM_ARRAY_TASK_ID]}

# Initialize Conda
CONDA_BASE=$(conda info --base)
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate lt-prof
source /home/peli/mem_profiler/setup.sh && python3 /home/peli/mem_profiler/backend/python-scripts/accel_sim.py --sample --replay-only ${WORKLOAD_NAME}
source /home/peli/mem_profiler/setup.sh && python3 /home/peli/mem_profiler/backend/python-scripts/accel_sim.py --sample --replay-only --no-write-allocate ${WORKLOAD_NAME}
