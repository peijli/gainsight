#!/bin/bash
#SBATCH --job-name=replay_gainsight
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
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

if conda activate gainsight; then
    echo "Activated gainsight environment"
else
    echo "gainsight environment not found, activating lt-prof environment"
    conda activate lt-prof
fi
if [ -z "$PROJECT_ROOT" ]; then
    PROJECT_ROOT=$(dirname $(dirname $(realpath $0)))
fi
echo "Running accel_sim.py with arguments: $args"
source $PROJECT_ROOT/setup.sh && python3 -u $PROJECT_ROOT/backend/python-scripts/accel_sim.py --replay-only --sample $args
