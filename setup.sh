#!/bin/bash

# Load conda
export CONDA_PATH=$HOME/gpgpu-sim/.conda
echo "CONDA_PATH: $CONDA_PATH"
conda activate $CONDA_PATH

# Backup system path
export SYSTEM_PATH=$PATH
echo "SYSTEM_PATH: $SYSTEM_PATH"
export SYSTEM_LD_LIBRARY_PATH=$LD_LIBRARY_PATH
echo "SYSTEM_LD_LIBRARY_PATH: $SYSTEM_LD_LIBRARY_PATH"
# Remove system CUDA installation
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v "cuda" | tr '\n' ':')
echo "\n"

# Configure CUDA installation from conda
export CUDA_INSTALL_PATH="$CONDA_PATH"
echo "CUDA_INSTALL_PATH: $CUDA_INSTALL_PATH"
# Configure CUDNN installation from conda
export CUDNN_PATH="$CONDA_PATH/lib/python3.13/site-packages/nvidia/cudnn"
echo "CUDNN_PATH: $CUDNN_PATH"
echo "\n"

export PATH=$CUDA_INSTALL_PATH/bin:$PATH
# Since ld is dumb as rocks and couldn't tell the difference between lib64 and lib
ln -sfn $CONDA_PATH/lib $CONDA_PATH/lib64
ln -sfn $CUDNN_PATH/lib $CUDNN_PATH/lib64
# Get rid of system CUDA load library path
export LD_LIBRARY_PATH="$CUDA_INSTALL_PATH/lib64:$CUDA_INSTALL_PATH/lib:$CUDNN_PATH/lib64:$CUDNN_PATH/lib:$CONDA_PATH:/usr/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:/usr/lib:"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
echo "PATH: $PATH"
echo "Environment setup complete \n"

# source accel-sim-framework/gpu-simulator/gpgpu-sim/setup_environment
export TRACER_TOOLS=$HOME/gpgpu-sim/accel-sim-framework/util/tracer_nvbit/tracer_tool
export TRACER_LIB=${TRACER_TOOLS}/tracer_tool.so
export TRACER_POST=${TRACER_TOOLS}/traces-processing/post-traces-processing
echo "Use LD_PRELOAD=$TRACER_LIB as prefix to run the program with tracer"
echo "Use $TRACER_POST [WD]/traces/kernelslist to process the traces"
export GPGPU_SIM=$HOME/gpgpu-sim/accel-sim-framework/gpu-simulator/gpgpu-sim
echo "Run source $GPGPU_SIM/setup_environment for GPGPU-Sim"
echo "Run source $HOME/gpgpu-sim/accel-sim-framework/gpu-simulator/setup_environment.sh for Accel-Sim"

#~/gpgpu-sim/gpgpu-sim_simulations/benchmarks/bin/11.8/release
