#!/bin/bash
#SBATCH --job-name=test_gpu_sharing
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=1-00:00:00

export CUDA_VISIBLE_DEVICES=0
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log

# Start MPS control daemon if not already running
if ! pgrep -x "nvidia-cuda-mps-control" > /dev/null; then
  nvidia-cuda-mps-control -d
fi

# Initialize Conda
CONDA_BASE=$(conda info --base)
source "$CONDA_BASE/etc/profile.d/conda.sh"

# Run the provided program in the command line
args=${1:?}; shift
conda activate lt-prof
nvidia-smi
source /home/peli/mem_profiler/setup.sh && python3 /home/peli/mem_profiler/backend/python-scripts/accel_sim.py $args
