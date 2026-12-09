#!/bin/bash

# Copyright 2025 Peijing Li and Stanford University
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#SBATCH --job-name=unsampled
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00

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
source $PROJECT_ROOT/setup.sh && python3 $PROJECT_ROOT/backend/python-scripts/accel_sim.py --trace-only --sample $args
