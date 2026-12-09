#!/bin/bash

# Copyright 2024 Peijing Li and Stanford University
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

########################################################################
# The preferred way to run GainSight is to use the docker image,
# where this script is not needed.
# Refer to https://github.com/peijli/gainsight/wiki/Installation for more details.
#
# For development purposes, this script is used to set up the environment
# for GainSight every time there is a new shell session.
#
# Dupliate this script to setup.sh and modify it as needed in case
# environment variables are not set correctly.
########################################################################

######################### SET ME #######################################
# If you want to run workloads under workloads/mlperf-hugging-face,
# Please set the following environment variable to your hugging face
# access token before running this script.
#
# export HUGGINGFACE_TOKEN="hf_XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
#
#########################################################################

# Get the current directory
# define PROJECT_ROOT if it is not already defined
if [ -z "$PROJECT_ROOT" ]; then
    PROJECT_ROOT=$(pwd)
fi
echo "PROJECT_ROOT: $PROJECT_ROOT"

# Activate the Python environment.
# Prefer the uv environment at $PROJECT_ROOT/.venv (created by `uv sync`, see pyproject.toml);
# otherwise fall back to a conda environment named gainsight (or lt-prof).
if [ -f "$PROJECT_ROOT/.venv/bin/activate" ]; then
    source "$PROJECT_ROOT/.venv/bin/activate"
    ENV_PREFIX=$VIRTUAL_ENV
    echo "Activated uv environment at $ENV_PREFIX"
else
    # Load conda, assuming it is already installed
    # Try to activate environment named gainsight first
    # If gainsight is not found, activate lt-prof
    if conda activate gainsight; then
        echo "Activated gainsight environment"
    else
        echo "gainsight environment not found, activating lt-prof environment"
        conda activate lt-prof
    fi
    # Check if conda is activated
    if [ -z "$CONDA_PREFIX" ]; then
        echo "Neither a uv environment ($PROJECT_ROOT/.venv) nor a conda environment is active."
        echo "Run 'uv sync' in $PROJECT_ROOT or activate a conda environment."
        return 1 2>/dev/null || exit 1
    fi
    ENV_PREFIX=$CONDA_PREFIX
fi

# Backup system path
export SYSTEM_PATH=$PATH
echo "SYSTEM_PATH: $SYSTEM_PATH"
export SYSTEM_LD_LIBRARY_PATH=$LD_LIBRARY_PATH
echo "SYSTEM_LD_LIBRARY_PATH: $SYSTEM_LD_LIBRARY_PATH"

# Get the current Python version, should be 3.12
PYTHON_VERSION=$(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "PYTHON_VERSION: $PYTHON_VERSION"

# Configure CUDA installation from conda
# Use which nvcc command to get path to CUDA toolkit
export CUDA_INSTALL_PATH=$(dirname $(dirname $(which nvcc)))
echo "CUDA_INSTALL_PATH: $CUDA_INSTALL_PATH"
# Remove system CUDA installation
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v "cuda" | tr '\n' ':')
export PATH=$CUDA_INSTALL_PATH/bin:$PATH
# Since ld is dumb as rocks and couldn't tell the difference between lib64 and lib
[ -e "$ENV_PREFIX/lib64" ] || ln -sfn $ENV_PREFIX/lib $ENV_PREFIX/lib64

# Configure CUDNN installation if CUDA is installed at CONDA_PREFIX
if [ -n "$CONDA_PREFIX" ] && [ "$CUDA_INSTALL_PATH" == "$CONDA_PREFIX" ]; then
    export CUDNN_PATH="$CONDA_PREFIX/lib/python$PYTHON_VERSION/site-packages/nvidia/cudnn"
    echo "CUDNN_PATH: $CUDNN_PATH"
    ln -sfn $CUDNN_PATH/lib $CUDNN_PATH/lib64
    export LD_LIBRARY_PATH="$CUDA_INSTALL_PATH/lib64:$CUDA_INSTALL_PATH/lib:$CUDNN_PATH/lib64:$CUDNN_PATH/lib:$CONDA_PREFIX:/usr/lib/x86_64-linux-gnu:/usr/lib:$LD_LIBRARY_PATH"
    export LDFLAGS="-L$CUDA_INSTALL_PATH/lib64 -L$CUDA_INSTALL_PATH/lib -L$CUDNN_PATH/lib64 -L$CUDNN_PATH/lib -L$CUDA_INSTALL_PATH -L$CONDA_PREFIX -L/usr/lib/x86_64-linux-gnu -L/usr/lib"
    export PYTHONPATH=$CONDA_PREFIX/nsight-compute/2022.3.0/extras/python:$PYTHONPATH
else
    # If CUDA is not installed at CONDA_PREFIX, set CUDNN_PATH to the default location
    export CUDNN_PATH="/usr/local/cuda"
    echo "CUDNN_PATH: $CUDNN_PATH"
    # Get rid of system CUDA load library path
    export LD_LIBRARY_PATH="$CUDA_INSTALL_PATH/lib64:$CUDA_INSTALL_PATH/lib:$ENV_PREFIX:/usr/lib/x86_64-linux-gnu:/usr/lib:"
    export LDFLAGS="-L$CUDA_INSTALL_PATH/lib64 -L$CUDA_INSTALL_PATH/lib -L$CUDA_INSTALL_PATH -L$ENV_PREFIX -L/usr/lib/x86_64-linux-gnu -L/usr/lib"
fi

echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
echo "LDFLAGS: $LDFLAGS"

echo "PATH: $PATH"
echo "Environment setup complete"
echo ""

# source accel-sim-framework/gpu-simulator/gpgpu-sim/setup_environment
# Configure Accel-Sim
export TRACER_PATH=$PROJECT_ROOT/backend/accel-sim/util/tracer_nvbit
export TRACER_TOOLS=${TRACER_PATH}/tracer_tool
export TRACER_LIB=${TRACER_TOOLS}/tracer_tool.so
export TRACER_POST=${TRACER_TOOLS}/traces-processing/post-traces-processing
echo "Use LD_PRELOAD=$TRACER_LIB as prefix to run the program with tracer"
echo "Use $TRACER_POST [WD]/traces/kernelslist to process the traces"
export GPGPU_SIM=$PROJECT_ROOT/backend/accel-sim/gpu-simulator/gpgpu-sim
echo "Run source $GPGPU_SIM/setup_environment for GPGPU-Sim"
echo "Run source $PROJECT_ROOT/backend/accel-sim/gpu-simulator/setup_environment.sh for Accel-Sim"

export PYTHONUNBUFFERED=1
