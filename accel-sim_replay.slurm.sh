#!/bin/bash
#SBATCH --job-name=replay_gainsight
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00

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
source /home/peli/mem_profiler/setup.sh && python3 /home/peli/mem_profiler/backend/python-scripts/accel_sim.py --sample --replay-only --no-write-allocate $args
