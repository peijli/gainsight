#!/usr/bin/env fish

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

########################################################################
# This script is DEPRECATED for production use. It is only used for
# development purposes. Please use the provided Docker container for
# production use.
########################################################################

# Get the current directory
# if PROJECT_ROOT is not already defined, define it
if test -z "$PROJECT_ROOT"
    set -x PROJECT_ROOT (pwd)
else
    echo "PROJECT_ROOT is already defined: $PROJECT_ROOT"
end

# If gainsight is not found, activate lt-prof
if conda activate gainsight
    echo "Activated gainsight environment"
else
    echo "gainsight environment not found, activating lt-prof environment"
    conda activate lt-prof
end
# Check if conda is activated
if test -z "$CONDA_PREFIX"
    echo "Conda environment is not activated. Please activate a conda environment."
    exit 1
end

# Backup system path
set -x SYSTEM_PATH $PATH
echo "SYSTEM_PATH: $SYSTEM_PATH"
set -x SYSTEM_LD_LIBRARY_PATH $LD_LIBRARY_PATH
echo "SYSTEM_LD_LIBRARY_PATH: $SYSTEM_LD_LIBRARY_PATH"
# Remove system CUDA installation from PATH
set new_path
for p in $PATH
    if not string match -q "*cuda*" $p
        set new_path $new_path $p
    end
end
set -x PATH $new_path

# Get the current Python version, should be 3.12
set -x PYTHON_VERSION (python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "PYTHON_VERSION: $PYTHON_VERSION"

# Configure CUDA installation from conda
set -x CUDA_INSTALL_PATH $CONDA_PREFIX
echo "CUDA_INSTALL_PATH: $CUDA_INSTALL_PATH"
# Configure CUDNN installation from conda
set -x CUDNN_PATH "$CONDA_PREFIX/lib/python$PYTHON_VERSION/site-packages/nvidia/cudnn"
echo "CUDNN_PATH: $CUDNN_PATH"

# Add CUDA bin to PATH
set -x PATH $CUDA_INSTALL_PATH/bin $PATH
# Since ld is dumb as rocks and couldn't tell the difference between lib64 and lib
ln -sfn $CONDA_PREFIX/lib $CONDA_PREFIX/lib64
ln -sfn $CUDNN_PATH/lib $CUDNN_PATH/lib64
# Set up LD_LIBRARY_PATH with CUDA paths
set -x LD_LIBRARY_PATH "$CUDA_INSTALL_PATH/lib64" "$CUDA_INSTALL_PATH/lib" "$CUDNN_PATH/lib64" "$CUDNN_PATH/lib" "$CONDA_PREFIX" "/usr/lib/x86_64-linux-gnu" "/usr/lib"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
set -x LDFLAGS "-L$CUDA_INSTALL_PATH/lib64 -L$CUDA_INSTALL_PATH/lib -L$CUDNN_PATH/lib64 -L$CUDNN_PATH/lib -L$CUDA_INSTALL_PATH -L$CONDA_PREFIX -L/usr/lib/x86_64-linux-gnu -L/usr/lib"

ln -sfn $PROJECT_ROOT/lib/nvbit_release/core/libnvbit.a $PROJECT_ROOT/backend/ncu-nvbit/libnvbit.a
echo "PATH: $PATH"
echo "Environment setup complete"
echo ""

# source accel-sim-framework/gpu-simulator/gpgpu-sim/setup_environment
# Configure Accel-Sim
set -x TRACER_PATH $PROJECT_ROOT/backend/accel-sim/util/tracer_nvbit
set -x TRACER_TOOLS $TRACER_PATH/tracer_tool
set -x TRACER_LIB $TRACER_TOOLS/tracer_tool.so
set -x TRACER_POST $TRACER_TOOLS/traces-processing/post-traces-processing
echo "Use LD_PRELOAD=$TRACER_LIB as prefix to run the program with tracer"
echo "Use $TRACER_POST [WD]/traces/kernelslist to process the traces"
set -x GPGPU_SIM $PROJECT_ROOT/backend/accel-sim/gpu-simulator/gpgpu-sim
echo "Run source $GPGPU_SIM/setup_environment for GPGPU-Sim"
echo "Run source $PROJECT_ROOT/backend/accel-sim/gpu-simulator/setup_environment.sh for Accel-Sim"

set -x PYTHONPATH "$CONDA_PREFIX/nsight-compute/2022.3.0/extras/python" $PYTHONPATH
