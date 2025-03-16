#!/bin/bash
#SBATCH --job-name=process_files
#SBATCH --array=1-15
#SBATCH --ntasks=1
#SBATCH --time=1-00:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=6
#SBATCH --output=process_files_%A_%a.out
#SBATCH --error=process_files_%A_%a.err

# List of input files
INPUT_FILES=(
    "/home/peli/mem_profiler/logs/batchCUBLAS/batchCUBLAS_2025-03-12_19-56-00.sim_cache.log"
    "/home/peli/mem_profiler/logs/generate/generate_2025-03-10_03-29-12.sim_cache.log"
    "/home/peli/mem_profiler/logs/generate_unsampled/generate_unsampled_2025-03-04_19-41-13.sim_cache.log"
    "/home/peli/mem_profiler/logs/llama_demo/llama_demo_2025-03-15_04-42-57.sim_cache.log"
    "/home/peli/mem_profiler/logs/polybench-2DConvolution/polybench-2DConvolution_2025-03-08_16-24-01.sim_cache.log"
    "/home/peli/mem_profiler/logs/polybench-3DConvolution/polybench-3DConvolution_2025-03-08_17-42-08.sim_cache.log"
    "/home/peli/mem_profiler/logs/polybench-3mm/polybench-3mm_2025-03-08_16-20-57.sim_cache.log"
    "/home/peli/mem_profiler/logs/polybench-atax/polybench-atax_2025-03-08_16-24-32.sim_cache.log"
    "/home/peli/mem_profiler/logs/polybench-bicg/polybench-bicg_2025-03-12_17-51-42.sim_cache.log"
    "/home/peli/mem_profiler/logs/polybench-fdtd2d/polybench-fdtd2d_2025-03-08_16-25-48.sim_cache.log"
    "/home/peli/mem_profiler/logs/polybench-gemm/polybench-gemm_2025-03-08_16-27-12.sim_cache.log"
    "/home/peli/mem_profiler/logs/polybench-mvt/polybench-mvt_2025-03-12_23-39-10.sim_cache.log"
    "/home/peli/mem_profiler/logs/polybench-gramschmidt/polybench-gramschmidt_2025-03-13_19-00-24.sim_cache.log"
    "/home/peli/mem_profiler/logs/polybench-syrk/polybench-syrk_2025-03-13_04-54-20.sim_cache.log"
    "/home/peli/mem_profiler/logs/XSBench/XSBench_2025-03-13_05-00-18.sim_cache.log"
)

WORKLOAD_NAMES=(
    "batchCUBLAS"
    "generate"
    "generate_unsampled"
    "llama_demo"
    "polybench-2DConvolution"
    "polybench-3DConvolution"
    "polybench-3mm"
    "polybench-atax"
    "polybench-bicg"
    "polybench-fdtd2d"
    "polybench-gemm"
    "polybench-mvt"
    "polybench-gramschmidt"
    "polybench-syrk"
    "XSBench"
)

INPUT_FILE=${INPUT_FILES[$SLURM_ARRAY_TASK_ID - 1]}
WORKLOAD_NAME=${WORKLOAD_NAMES[$SLURM_ARRAY_TASK_ID - 1]}

# Initialize Conda
CONDA_BASE=$(conda info --base)
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate lt-prof
source /home/peli/mem_profiler/setup.sh && python3 /home/peli/mem_profiler/backend/python-scripts/accel_sim.py --sample --post-process ${INPUT_FILE} ${WORKLOAD_NAME}
