#!/bin/bash
#SBATCH --job-name=polybench_%A
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-4

# Define the array of workload arguments
declare -a workloads=(
    # "polybench-2DConvolution"
    "polybench-2mm"
    # "polybench-3DConvolution"
    # "polybench-3mm"
    # "polybench-adi"
    # "polybench-atax"
    # "polybench-bicg"
    "polybench-correlation"
    "polybench-covariance"
    # "polybench-fdtd2d"
    # "polybench-gemm"
    # "polybench-gemver"
    # "polybench-gesummv"
    # "polybench-gramschmidt"
    # "polybench-jacobi1D"
    # "polybench-jacobi2D"
    # "polybench-lu"
    # "polybench-mvt"
    "polybench-syr2k"
    "polybench-syrk"
)

# set working directory for workloads
WORDLOAD_DIR=/home/peli/mem_profiler/workloads/polybenchGpu/bin

# Get the argument for this job array task
arg=${workloads[$SLURM_ARRAY_TASK_ID]}

# Create logs directory if it doesn't exist
mkdir -p logs/polybench-slurm

# Redirect output and error to log files
exec 1>logs/polybench-slurm/${arg}.out
exec 2>logs/polybench-slurm/${arg}.err

echo "Starting job for workload: $arg"
echo "Job ID: $SLURM_JOB_ID, Array Task ID: $SLURM_ARRAY_TASK_ID"
echo "Running on node: $(hostname)"
echo "Current working directory: $(pwd)"
echo "Current time: $(date)"

# Initialize Conda
CONDA_BASE=$(conda info --base)
source "$CONDA_BASE/etc/profile.d/conda.sh"

# Run the provided program
conda activate lt-prof
echo "Running accel_sim.py with arguments: $arg"
source /home/peli/mem_profiler/setup.sh && python3 /home/peli/mem_profiler/backend/python-scripts/accel_sim.py --sample --replay-only $WORDLOAD_DIR/$arg

echo "Job completed at: $(date)"