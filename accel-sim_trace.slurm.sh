#!/bin/bash
#SBATCH --job-name=trace_gainsight
#SBATCH --gres=shard:2
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00

# export CUDA_VISIBLE_DEVICES=0

# Initialize Conda
CONDA_BASE=$(conda info --base)
source "$CONDA_BASE/etc/profile.d/conda.sh"

# Run the provided program in the command line
args="$@"
if [ -z "$args" ]; then
  echo "No arguments provided. Exiting."
  exit 1
fi
conda activate lt-prof
echo "Running accel_sim.py with arguments: $args"
source /home/peli/mem_profiler/setup.sh && python3 /home/peli/mem_profiler/backend/python-scripts/accel_sim.py --sample --delete --trace-only $args
