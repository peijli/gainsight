#!/bin/bash
#SBATCH --job-name=mlperf_%A
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-5

# Define the array of workload arguments
declare -a workloads=(
    "bert-base-uncased.py"
    "gpt-j-6b.py"
    "llama-3.2-1b.py"
    "llama-3.2-11b-vision.py"
    "resnet-18.py"
    "stable-diffusion.py"
)

# set working directory for workloads
WORDLOAD_DIR=/home/peli/mem_profiler/workloads/hugging-face
LOG_DIRNAME=mlperf_slurm

# Get the argument for this job array task
arg=${workloads[$SLURM_ARRAY_TASK_ID]}

# Create logs directory if it doesn't exist
mkdir -p logs/$LOG_DIRNAME

# Redirect output and error to log files
exec 1>logs/$LOG_DIRNAME/${arg}.out
exec 2>logs/$LOG_DIRNAME/${arg}.err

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
source /home/peli/mem_profiler/setup.sh && python3 /home/peli/mem_profiler/backend/python-scripts/accel_sim.py --sample --delete --trace-only python3 $WORDLOAD_DIR/$arg

echo "Job completed at: $(date)"